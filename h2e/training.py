"""Mixture sampling, supervision, LoRA parameters and checkpoint I/O."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np

LOSSES = ("l1", "smooth_l1", "mse")
DEFAULT_TARGETS = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def _read_episodes(path: Path):
    """JSONL (one episode per line) or JSON {"episodes": [...]}."""
    with open(path) as fh:
        head = fh.read(1)
        fh.seek(0)
        if path.suffix == ".json" and head == "{":
            data = json.load(fh)
            for i, ep in enumerate(data["episodes"] if isinstance(data, dict) else data):
                yield f"{path.name}#{i}", ep
            return
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                yield f"{path.name}:{line_no}", json.loads(line)


def episode_hs_id(ep):
    """Hard-state id of a recovery episode (converter: ep["hs_id"] / ep["hard_state"]["hs_id"])."""
    hs = ep.get("hs_id")
    if hs is None:
        hs = (ep.get("hard_state") or {}).get("hs_id")
    return None if hs is None else str(hs)


class EpisodeSource:
    """All episodes of one mixture source, flattened to trainable (episode, step) samples.
    unit: "sample" (uniform over labelled states), "episode" (episode, then state), "state"
    (hard state hs_id with >= 1 successful recovery, then one of ITS successful
    attempts uniformly, then a labelled step -- a state rescued 3 times weighs the same as one
    rescued once). state_report (unit "state"): the converter's <out>.states.json; states whose
    attempts all failed are counted there and never trained on."""

    def __init__(
        self,
        name: str,
        files: list[str],
        weight: float,
        unit: str = "sample",
        frames_root: str | None = None,
        state_report: str | None = None,
    ):
        from .runtime import sha256_file

        if unit not in ("sample", "episode", "state"):
            raise ValueError(f"source {name}: unit must be 'sample', 'episode' or 'state'")
        self.name, self.weight, self.unit = name, float(weight), unit
        self.episodes: list[dict] = []
        self.files = []
        for f in files:
            path = Path(f).resolve()
            self.files.append({"path": str(path), "sha256": sha256_file(path)})
            root = Path(frames_root).resolve() if frames_root else path.parent
            for where, ep in _read_episodes(path):
                ep["_root"] = str(root)
                ep["_where"] = where
                self._check(ep)
                self.episodes.append(ep)
        self.samples = [
            (ei, t)
            for ei, ep in enumerate(self.episodes)
            for t, st in enumerate(ep["steps"])
            if self._trainable(st)
        ]
        self.by_episode: dict[int, list[int]] = {}
        for ei, t in self.samples:
            self.by_episode.setdefault(ei, []).append(t)
        if not self.samples:
            raise ValueError(f"source {name} has no trainable samples")
        kinds = {ep.get("source") for ep in self.episodes}
        if {"harness_recovery", "harness_full"} <= kinds:
            raise ValueError(
                f"source {name} mixes harness_recovery and harness_full episodes: put them in "
                "separate sources so the mixing ratio is an explicit weight"
            )
        # unit "state": hs_id -> attempt (session_id) -> episode indices with labelled steps
        # (a session can split into several episodes at a /reset; the attempt is the unit)
        self.by_state: dict[str, dict[str, list[int]]] = {}
        self.state_info = None
        if unit == "state":
            for ei in sorted(self.by_episode):
                ep = self.episodes[ei]
                hs = episode_hs_id(ep)
                if hs is None:
                    raise ValueError(
                        f"source {name}: unit 'state' needs hs_id on every episode "
                        f"({ep['_where']} has none)"
                    )
                sid = str(ep.get("session_id") or ep["_where"])
                self.by_state.setdefault(hs, {}).setdefault(sid, []).append(ei)
            self.state_info = self._state_report(state_report)

    def _state_report(self, path):
        """Cross-check against the converter's per-state attempt table (if given)."""
        from .runtime import sha256_file

        info = {
            "states_trained": len(self.by_state),
            "successful_attempts_per_state": {
                hs: len(v) for hs, v in sorted(self.by_state.items())
            },
        }
        if not path:
            info["report"] = None
            return info
        rep = json.loads(Path(path).read_text())
        states = rep["states"]
        failed = sorted(hs for hs, v in states.items() if int(v["successes"]) == 0)
        missing = sorted(hs for hs in self.by_state if hs not in states)
        over = sorted(
            hs
            for hs, att in self.by_state.items()
            if hs in states and len(att) > int(states[hs]["successes"])
        )
        if missing or over or any(hs in self.by_state for hs in failed):
            raise ValueError(
                f"source {self.name}: state report {path} disagrees with the episodes "
                f"(missing {missing[:5]}, more successes than reported {over[:5]})"
            )
        info.update(
            report=str(Path(path).resolve()),
            report_sha256=sha256_file(Path(path)),
            states_in_report=len(states),
            states_all_failed=len(failed),
            states_all_failed_ids=failed,
            states_success_no_labels=sorted(
                hs
                for hs, v in states.items()
                if int(v["successes"]) > 0 and hs not in self.by_state
            ),
            attempts_total=sum(int(v["attempts"]) for v in states.values()),
            successes_total=sum(int(v["successes"]) for v in states.values()),
        )
        return info

    @staticmethod
    def _trainable(step) -> bool:
        has_label = step.get("label") is not None or step.get("label_metric") is not None
        return bool(step.get("train", True)) and has_label

    @staticmethod
    def _check(ep):
        for key in ("episode_id", "instruction", "steps"):
            if key not in ep:
                raise ValueError(f"{ep.get('_where')}: missing {key}")
        for t, st in enumerate(ep["steps"]):
            frames = st.get("frames")
            if not frames or any(not frames.get(v) for v in ("front", "right", "back", "left")):
                raise ValueError(
                    f"{ep['_where']} step {t}: needs frames front/right/back/left "
                    "(render them before training)"
                )
            for key in ("label", "label_metric"):
                if st.get(key) is not None and np.asarray(st[key]).shape not in ((8, 3), (24,)):
                    raise ValueError(f"{ep['_where']} step {t}: {key} must be 8x3")

    def pick(self, rng: random.Random) -> tuple[int, int]:
        if self.unit == "state":
            hs = rng.choice(sorted(self.by_state))  # 1) state (equal weight)
            att = self.by_state[hs]
            sid = rng.choice(sorted(att))  # 2) one of its successful attempts
            ei = rng.choice(att[sid])  # (episode of that attempt)
            return ei, rng.choice(self.by_episode[ei])  # 3) a labelled step
        if self.unit == "episode":
            ei = rng.choice(sorted(self.by_episode))
            return ei, rng.choice(self.by_episode[ei])
        return rng.choice(self.samples)


def load_mixture(config_path: str) -> list[EpisodeSource]:
    """{"sources": [{"name", "files": [...], "weight", "unit"?, "frames_root"?}]}; relative
    file paths are relative to the config file. Weights are normalised to sum 1."""
    cfg_path = Path(config_path).resolve()
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    sources = []
    for s in cfg["sources"]:
        files = [
            str((cfg_path.parent / f).resolve()) if not os.path.isabs(f) else f for f in s["files"]
        ]
        root = s.get("frames_root")
        if root and not os.path.isabs(root):
            root = str((cfg_path.parent / root).resolve())
        rep = s.get("state_report")
        if rep and not os.path.isabs(rep):
            rep = str((cfg_path.parent / rep).resolve())
        if "weight" not in s:
            raise ValueError(f"source {s.get('name')}: weight must be given explicitly")
        sources.append(
            EpisodeSource(s["name"], files, s["weight"], s.get("unit", "sample"), root, rep)
        )
    if any(s.weight <= 0 for s in sources):
        raise ValueError("source weights must be > 0")
    return sources


def build_schedule(
    sources: list[EpisodeSource],
    n_items: int,
    seed: int,
    max_sample_size: int,
    history_mode: str,
    overfit_items: int = 0,
) -> list[dict]:
    """Deterministic list of micro-samples: which source / episode / step and which history
    indices (official sample_indices, isolated RNG). overfit_items > 0 repeats the first
    ``overfit_items`` entries (one-batch overfit test)."""
    from .runtime import sample_history

    pick_rng, hist_rng = random.Random(seed), random.Random(seed + 1)
    weights = np.array([s.weight for s in sources], dtype=np.float64)
    cum = np.cumsum(weights / weights.sum())
    base_n = overfit_items if overfit_items > 0 else n_items
    items = []
    for _ in range(base_n):
        si = int(min(np.searchsorted(cum, pick_rng.random(), side="right"), len(sources) - 1))
        ei, t = sources[si].pick(pick_rng)
        idx = sample_history(t + 1, max_sample_size, hist_rng, history_mode)
        items.append({"src": si, "ep": ei, "t": t, "idx": idx})
    if overfit_items > 0:
        items = [items[i % overfit_items] for i in range(n_items)]
    return items


def schedule_stats(sources, schedule) -> dict:
    out = {}
    for si, s in enumerate(sources):
        mine = [it for it in schedule if it["src"] == si]
        out[s.name] = {
            "weight": s.weight,
            "unit": s.unit,
            "episodes_available": len(s.episodes),
            "samples_available": len(s.samples),
            "draws": len(mine),
            "distinct_samples_drawn": len({(it["ep"], it["t"]) for it in mine}),
            "distinct_episodes_drawn": len({it["ep"] for it in mine}),
            "files": s.files,
        }
        out[s.name]["weight_normalised"] = s.weight / sum(x.weight for x in sources)
        if s.unit == "state":
            per = {}
            for it in mine:
                hs = episode_hs_id(s.episodes[it["ep"]])
                per[hs] = per.get(hs, 0) + 1
            out[s.name]["state"] = {
                **s.state_info,
                "distinct_states_drawn": len(per),
                "draws_per_state_min_max": [min(per.values()), max(per.values())] if per else None,
            }
    return out


class ScheduleDataset:
    """Map-style dataset over the schedule; inputs come from the official on_demand path."""

    def __init__(
        self,
        sources,
        schedule,
        processor,
        robot_type="habitat_nav",
        max_sample_size=16,
        input_path="precompute",
    ):
        self.sources, self.schedule, self.processor = sources, schedule, processor
        self.robot_type, self.max_sample_size, self.input_path = (
            robot_type,
            max_sample_size,
            input_path,
        )
        self._builder = None

    def __len__(self):
        return len(self.schedule)

    def __getitem__(self, i):
        import torch

        from .runtime import (
            build_model_inputs,
            load_frame,
            make_input_builder,
            normalize_waypoints,
        )

        if self._builder is None:
            self._builder = make_input_builder(
                self.processor, max_sample_size=self.max_sample_size, robot_type=self.robot_type
            )
        it = self.schedule[i]
        src = self.sources[it["src"]]
        ep = src.episodes[it["ep"]]
        step = ep["steps"][it["t"]]
        root = Path(ep["_root"])
        step_images = {}
        for s in it["idx"]:
            frames = ep["steps"][s]["frames"]
            step_images[s] = [
                load_frame(frames[v] if os.path.isabs(frames[v]) else root / frames[v])
                for v in ("front", "right", "back", "left")
            ]
        instruction = step.get("instruction") or ep["instruction"]
        inputs = build_model_inputs(
            self._builder, step_images, it["t"] + 1, instruction, it["idx"], path=self.input_path
        )
        if step.get("label") is not None:
            label = np.asarray(step["label"], dtype=np.float64).reshape(8, 3)
        else:
            label = normalize_waypoints(step["label_metric"], self.robot_type)
        return {
            "inputs": inputs,
            "label": torch.tensor(label.reshape(-1), dtype=torch.float32),
            "src": it["src"],
            "seq_len": int(inputs["input_ids"].shape[-1]),
            "n_hist": len(it["idx"]),
        }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def load_base(model_path: str, device: str, dtype: str, allow_big_cpu: bool = False):
    """Official loader (validate_checkpoint + strict loading info), on the requested device."""
    import torch
    from navgpt.vla.runtime.inference import load_from_pretrained

    if device == "cpu" and not allow_big_cpu:
        size = sum(p.stat().st_size for p in Path(model_path).glob("*.safetensors"))
        if size > 2 * 1024**3:
            raise SystemExit(
                f"refusing to load {size / 1e9:.1f} GB of weights on CPU "
                "(large checkpoint); use --device cuda"
            )
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32, "auto": "auto"}[dtype]
    return load_from_pretrained(model_path, dtype=torch_dtype, device=device)


def set_train_mode(model, train: bool = True):
    from .runtime import unwrap

    model.train(train)
    unwrap(model).model.visual.eval()  # frozen tower: no checkpointing, no dropout


def setup_lora(model, args):
    """Freeze everything, LoRA on LLM decoder linear layers, action head full-param fp32."""
    import torch
    from peft import LoraConfig, get_peft_model

    from .runtime import lora_target_regex

    for p in model.parameters():
        p.requires_grad_(False)
    layers = [int(x) for x in args.lora_layers.split(",")] if args.lora_layers else None
    targets = [m.strip() for m in args.lora_targets.split(",") if m.strip()]
    cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=lora_target_regex(targets, layers),
        bias="none",
        init_lora_weights=True,
    )
    peft_model = get_peft_model(model, cfg)
    inner = peft_model.base_model.model
    inner.action_head.to(torch.float32)  # fp32 master copy of the head
    for p in inner.action_head.parameters():
        p.requires_grad_(True)
    if args.gradient_checkpointing:
        inner.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    lora_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = list(inner.action_head.parameters())
    bad = [
        n
        for n, p in peft_model.named_parameters()
        if p.requires_grad and "lora_" not in n and ".action_head." not in f".{n}"
    ]
    if bad or any("visual" in n for n, p in peft_model.named_parameters() if p.requires_grad):
        raise RuntimeError(f"unexpected trainable parameters: {bad[:5]}")
    return peft_model, lora_params, head_params


def make_loss(kind: str, dim_weights):
    import torch

    w = torch.tensor(np.tile(np.asarray(dim_weights, dtype=np.float32), 8))

    def loss_fn(pred, target):
        diff = pred.float() - target.float()
        if kind == "l1":
            per = diff.abs()
        elif kind == "smooth_l1":
            per = torch.nn.functional.smooth_l1_loss(
                pred.float(), target.float(), reduction="none", beta=0.05
            )
        else:
            per = diff.pow(2)
        return (per * w.to(per.device)).mean()

    return loss_fn


def lr_lambda_factory(warmup: int, total: int, min_ratio: float):
    def f(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if total <= warmup:
            return 1.0
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))

    return f


def save_checkpoint(
    out_dir: Path, peft_model, head_dtype, step: int, meta: dict, optimizer=None, scheduler=None
):
    """adapter (peft format) + action head (serving dtype + fp32 master) + meta; optimizer
    state only when given (kept for the latest checkpoint, to save disk)."""
    import torch
    from safetensors.torch import save_file

    from .runtime import HEAD_FILE, HEAD_FILE_FP32, META_FILE, sha256_file, unwrap

    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir), safe_serialization=True)
    head = unwrap(peft_model).action_head
    sd = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    save_file({k: v.to(head_dtype) for k, v in sd.items()}, str(out_dir / HEAD_FILE))
    save_file({k: v.float() for k, v in sd.items()}, str(out_dir / HEAD_FILE_FP32))
    if optimizer is not None:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "step": step,
            },
            out_dir / "optimizer.pt",
        )
    files = {
        p.name: sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name not in (META_FILE, "README.md")
    }
    with open(out_dir / META_FILE, "w") as fh:
        json.dump({**meta, "step": step, "files_sha256": files}, fh, indent=1)


def _parent_meta(adir: str) -> dict | None:
    """Record the source weights and data manifest when starting the second round."""
    if not adir:
        return None
    from .runtime import adapter_meta

    m = adapter_meta(adir)
    mf = Path(adir).parent / "data_manifest.json"
    if mf.exists():
        with open(mf) as fh:
            pm = json.load(fh)
        m["data_manifest"] = {
            "data_sha256": pm.get("data_sha256"),
            "sources": {k: {"files": v.get("files")} for k, v in pm.get("sources", {}).items()},
            "parent": pm.get("parent"),
        }
    return m


def init_from_adapter(adir: Path, peft_model):
    """DAgger round k+1: start from round k's adapter + fp32 head (fresh optimizer / schedule)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    from .runtime import ADAPTER_WEIGHTS, HEAD_FILE_FP32, unwrap

    res = set_peft_model_state_dict(peft_model, load_file(str(adir / ADAPTER_WEIGHTS)))
    unexpected = getattr(res, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(f"adapter keys do not match this LoRA config: {unexpected[:3]}")
    head = unwrap(peft_model).action_head
    head.load_state_dict(
        {
            k: v.to(next(head.parameters()).device)
            for k, v in load_file(str(adir / HEAD_FILE_FP32)).items()
        },
        strict=True,
    )


def rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def source_costs(src) -> dict:
    """Sum of numeric ep["cost"] fields (env_steps, harness_tokens, ...) over the source."""
    tot: dict = {}
    for ep in src.episodes:
        for k, v in (ep.get("cost") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                tot[k] = tot.get(k, 0) + v
    return tot


def build_manifest(args, sources, schedule) -> dict:
    import hashlib

    sched_sha = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    stats = schedule_stats(sources, schedule)
    for s in sources:
        stats[s.name]["cost_totals"] = source_costs(s)
    data_sha = hashlib.sha256(
        json.dumps(
            {"files": [f for s in sources for f in s.files], "schedule": sched_sha}, sort_keys=True
        ).encode()
    ).hexdigest()
    return {
        "data_config": str(Path(args.data_config).resolve()),
        "sources": stats,
        "schedule_sha256": sched_sha,
        "data_sha256": data_sha,
        "micro_samples": len(schedule),
        "optimizer_steps": args.steps,
        "grad_accum": args.grad_accum,
    }


def _forward(peft_model, inputs):
    """One /act-shaped request. Micro-batch is 1 by design: the official path never pads and
    the head reads hidden_states[:, -1], so a padded batch would read pad tokens; batching is
    done by gradient accumulation instead (no variable-length batch exists to get wrong)."""
    from .runtime import actions_forward

    if inputs["input_ids"].shape[0] != 1 or int(inputs["attention_mask"].min()) != 1:
        raise RuntimeError("training feeds exactly one unpadded request per forward")
    return actions_forward(peft_model, inputs)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model-path", required=True, help="NavGPT3 checkpoint dir (official format)")
    p.add_argument("--data-config", required=True, help="mixture JSON (sources, files, weights)")
    p.add_argument("--out", required=True)
    p.add_argument(
        "--dtype",
        default="bf16",
        choices=("bf16", "fp32", "auto"),
        help="base weights dtype (bf16 = checkpoint dtype, as served)",
    )
    p.add_argument("--seed", type=int, default=20261029)
    p.add_argument("--steps", type=int, default=1000, help="optimizer steps (equal across arms)")
    p.add_argument("--grad-accum", type=int, default=16, help="micro-samples per optimizer step")
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA learning rate")
    p.add_argument("--head-lr", type=float, default=2e-5, help="action head learning rate")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=30)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--loss", default="l1", choices=LOSSES)
    p.add_argument(
        "--dim-weights", default="1,1,1", help="loss weights for normalised (x, y, theta)"
    )
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default=DEFAULT_TARGETS)
    p.add_argument("--lora-layers", default="", help="comma list of LLM layer ids; empty = all")
    p.add_argument("--gradient-checkpointing", type=int, default=1)
    p.add_argument("--max-sample-size", type=int, default=16, help="history steps (official 16)")
    p.add_argument("--history-mode", default="random", choices=("random", "latest"))
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--save-optimizer", default="final", choices=("none", "final", "every"))
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument(
        "--init-adapter", default="", help="previous round's checkpoint, FRESH optimizer + schedule"
    )
    p.add_argument("--input-path", default="precompute", choices=("precompute", "on_demand"))
    p.add_argument("--dry-run", action="store_true", help="build the sampling schedule and exit")
    return p.parse_args(argv)
