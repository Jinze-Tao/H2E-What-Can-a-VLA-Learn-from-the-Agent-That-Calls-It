"""Distributed training. Each rank processes a stride of the same sample schedule.
Gradients are averaged over the effective batch before one optimizer step.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

from . import training as T


class _Strided:
    """Micro-samples [lo, hi) of the schedule that belong to this rank (k % world == rank), in schedule order."""

    def __init__(self, dataset, lo, hi, rank, world):
        self.ds, self.idx = dataset, [k for k in range(lo, hi) if k % world == rank]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


def train(args):
    import torch
    import torch.distributed as dist

    from .runtime import code_fingerprint, env_versions, unwrap

    rank, world, local = (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
    )
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    if args.grad_accum % world:
        raise SystemExit(
            "grad_accum {} must be a multiple of the world size {}".format(args.grad_accum, world)
        )
    args.schedule_total = args.steps
    lr_sched = {
        "warmup_steps": args.warmup_steps,
        "total_steps": args.schedule_total,
        "min_lr_ratio": args.min_lr_ratio,
    }
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    sources = T.load_mixture(args.data_config)
    n_steps = args.steps
    total_micro = n_steps * args.grad_accum
    schedule = T.build_schedule(
        sources, total_micro, seed, args.max_sample_size, args.history_mode, 0
    )
    manifest = T.build_manifest(args, sources, schedule)
    manifest.update(
        optimizer_steps=n_steps,
        global_steps=[0, args.steps],
        lr_schedule=lr_sched,
        stage=None,
        world=world,
        budget_note="equal optimizer-update budget; micro-samples split over GPUs",
    )
    if rank == 0:
        with open(out / "data_manifest.json", "w") as fh:
            json.dump(manifest, fh, indent=1)
        with open(out / "schedule.jsonl", "w") as fh:
            for it in schedule:
                fh.write(json.dumps(it) + "\n")
        print(
            f"[train] world {world}, {total_micro} micro-samples, data_sha256={manifest['data_sha256'][:12]}",
            flush=True,
        )
    if args.dry_run:
        dist.destroy_process_group()
        return
    args.device = "cuda"
    model, processor = T.load_base(args.model_path, "cuda", args.dtype)
    serve_head_dtype = next(model.action_head.parameters()).dtype
    torch.manual_seed(seed)  # same LoRA init on every rank (= training)
    peft_model, lora_params, head_params = T.setup_lora(model, args)
    if args.init_adapter:
        T.init_from_adapter(
            Path(args.init_adapter), peft_model
        )  # fresh optimizer + schedule; every rank loads
        if rank == 0:
            print(f"[train] initialised LoRA + head from {args.init_adapter}", flush=True)
    trainable = lora_params + head_params
    with torch.no_grad():
        for p in trainable:
            dist.broadcast(p.data, 0)
    n_lora, n_head = sum(p.numel() for p in lora_params), sum(p.numel() for p in head_params)
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.head_lr, "weight_decay": args.weight_decay},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, T.lr_lambda_factory(args.warmup_steps, args.schedule_total, args.min_lr_ratio)
    )
    meta = {
        "args": vars(args),
        "base_model": str(Path(args.model_path).resolve()),
        "data_sha256": manifest["data_sha256"],
        "schedule_sha256": manifest["schedule_sha256"],
        "code_md5": code_fingerprint(),
        "versions": env_versions(),
        "trainable": {"lora": n_lora, "head": n_head},
        "parent": T._parent_meta(args.init_adapter) if args.init_adapter else None,
        "lineage": "init_adapter" if args.init_adapter else "base",
        "stage": None,
        "lr_schedule": lr_sched,
        "global_steps": [0, args.steps],
        "world": world,
        "trainer": "train.py",
    }
    dataset = T.ScheduleDataset(
        sources,
        schedule,
        processor,
        max_sample_size=args.max_sample_size,
        input_path=args.input_path,
    )
    mine = _Strided(dataset, 0, total_micro, rank, world)
    loader = torch.utils.data.DataLoader(
        mine,
        batch_size=None,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=2 if args.num_workers else None,
        persistent_workers=False,
    )
    data_iter = iter(loader)
    loss_fn = T.make_loss(args.loss, [float(x) for x in args.dim_weights.split(",")])
    device = next(unwrap(peft_model).action_head.parameters()).device
    names = [s.name for s in sources]
    log_fh = open(out / "train_log.jsonl", "a") if rank == 0 else None
    T.set_train_mode(peft_model, True)
    torch.cuda.reset_peak_memory_stats()
    per_rank = args.grad_accum // world
    for step in range(0, args.steps):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        # loss sum / count per source, sequence lengths: summed over ranks for the log
        stat = torch.zeros(2 * len(names) + 3, dtype=torch.float64, device=device)
        for _ in range(per_rank):
            item = next(data_iter)
            inputs = {k: v.to(device) for k, v in item["inputs"].items()}
            pred = T._forward(peft_model, inputs)
            loss = loss_fn(pred, item["label"].to(device).unsqueeze(0))
            (loss / args.grad_accum).backward()
            lv = float(loss.detach())
            stat[2 * item["src"]] += lv
            stat[2 * item["src"] + 1] += 1
            stat[-3] += lv
            stat[-2] += item["seq_len"]
            stat[-1] = max(float(stat[-1]), item["seq_len"])
        for p in trainable:  # sum of the per-rank partial sums = the 16-sample gradient
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm))
        optimizer.step()
        scheduler.step()
        mx = stat[-1].clone()
        dist.all_reduce(stat, op=dist.ReduceOp.SUM)
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        done = step + 1
        if rank == 0:
            rec = {
                "step": done,
                "loss": float(stat[-3] / args.grad_accum),
                "loss_by_source": {
                    names[i]: float(stat[2 * i] / stat[2 * i + 1])
                    for i in range(len(names))
                    if stat[2 * i + 1] > 0
                },
                "grad_norm": gnorm,
                "lr": scheduler.get_last_lr()[0],
                "seq_len_mean": float(stat[-2] / args.grad_accum),
                "seq_len_max": int(mx),
                "sec": round(time.time() - t0, 3),
                "rss_mb": round(T.rss_mb()),
                "world": world,
                "cuda_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()
            if done % args.log_every == 0 or done == args.steps or done == 1:
                print("[train] " + json.dumps(rec), flush=True)
        final = done == args.steps
        if final or (args.save_every and done % args.save_every == 0):
            # identical parameters on every rank (same grads, same optimizer): check a checksum before saving
            cs = (
                torch.stack([p.detach().float().sum() for p in trainable]).double().sum().reshape(1)
            )
            g = [torch.zeros_like(cs) for _ in range(world)]
            dist.all_gather(g, cs)
            if rank == 0:
                vals = [float(x) for x in g]
                if max(vals) - min(vals) > 1e-6 * max(1.0, abs(vals[0])):
                    raise SystemExit("ranks diverged: parameter checksums {}".format(vals))
                keep_opt = args.save_optimizer == "every" or (
                    final and args.save_optimizer == "final"
                )
                name = "final" if final else f"ckpt_step{done:06d}"
                T.save_checkpoint(
                    out / name,
                    peft_model,
                    serve_head_dtype,
                    done,
                    meta,
                    optimizer if keep_opt else None,
                    scheduler if keep_opt else None,
                )
                print(f"[train] saved {out / name}", flush=True)
            dist.barrier()
    if log_fh:
        log_fh.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    train(T.parse_args())
