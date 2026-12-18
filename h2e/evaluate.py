"""Roll out the standalone policy and summarize per-episode navigation metrics."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

from .geometry import compose_relative, suggests_arrival


class Controller:
    """Use the last prediction to test arrival, and waypoint two for execution."""

    def __init__(self):
        self.previous = False

    def step(self, waypoints):
        if len(waypoints) != 8 or any(
            len(w) != 3 or not all(map(math.isfinite, w)) for w in waypoints
        ):
            raise ValueError("Expected eight finite metric (x,y,yaw) waypoints")
        arrived = suggests_arrival(waypoints)
        stop = self.previous and arrived
        self.previous = arrived
        return None if stop else waypoints[1]


def summarize(rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Empty evaluation")
    ds = [
        r["distance_to_goal"]
        for r in rows
        if r.get("distance_to_goal") is not None and math.isfinite(r["distance_to_goal"])
    ]
    return dict(
        episodes=len(rows),
        SR=100 * mean(r["success"] for r in rows),
        OSR=100 * mean(r["oracle_success"] for r in rows),
        SPL=100 * mean(r["spl"] for r in rows),
        NE=mean(ds) if ds else None,
        finite=len(ds),
    )


def load_policy(base, adapter=None, device="cuda", merge=False):
    from navgpt.vla.runtime.inference import load_from_pretrained

    from .runtime import load_adapter_into, make_agent

    model, processor = load_from_pretrained(str(base), device=device)
    model = load_adapter_into(model, adapter, merge=merge)
    return make_agent(model, processor)


def episode(policy, env, index, seed=20261028, limit=500, timeout=2400):
    """One episode, with no planner calls. The environment computes geodesic metrics."""
    import numpy as np
    from navgpt.planner.tools.vla_client import pose_unchanged
    from navgpt.vla.images import decode_base64_to_image

    random.seed(seed)
    np.random.seed(seed)
    meta = env.set_episode_by_index(index)
    policy.reset()
    ctrl = Controller()
    stuck = False
    start = time.monotonic()
    status = "step_limit"
    for _ in range(limit):
        if time.monotonic() - start >= timeout:
            status = "timeout"
            break
        observation = env.observe_pano()
        images = [
            decode_base64_to_image(observation["raw_views"][v])
            for v in ("front", "right", "back", "left")
        ]
        pose = observation["pose"]
        command = ctrl.step(policy.act(images, meta["instruction"]))
        if time.monotonic() - start >= timeout:
            status = "timeout"
            break
        if command is None:
            env.step(0)
            status = "stopped"
            break
        position, rotation = compose_relative(pose["position"], pose["rotation_wxyz"], *command)
        result = env.teleport(position, rotation, theta=-float(command[2]), is_stuck=stuck)
        if result["truncated"] or result["terminated"]:
            break
        stuck = pose_unchanged(pose, result["pose"])
    metrics = env.evaluate()
    if not math.isfinite(metrics["distance_to_goal"]):
        metrics["distance_to_goal"] = None
    return dict(index=index, episode_id=meta["episode_id"], status=status, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    audit = cmd.add_parser("summarize")
    audit.add_argument("input", type=Path)
    sim = cmd.add_parser("run")
    for k in ("base", "scenes", "episodes", "gt", "output"):
        sim.add_argument("--" + k, required=True, type=Path)
    sim.add_argument("--sim-python", help="Optional Habitat environment interpreter (POSIX)")
    sim.add_argument("--adapter", type=Path)
    sim.add_argument("--merge", action="store_true")
    sim.add_argument("--count", type=int)
    sim.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if args.cmd == "summarize":
        with args.input.open() as f:
            print(json.dumps(summarize(json.loads(row) for row in f if row.strip()), indent=2))
        return
    from .bridge import Simulator
    from .simulator import evaluation_env

    policy = load_policy(args.base, args.adapter, merge=args.merge)
    env = (
        Simulator(args.sim_python, args.scenes, args.episodes, args.gt)
        if args.sim_python
        else evaluation_env(args.scenes, args.episodes, args.gt)
    )
    try:
        n = env.episode_count
        end = n if args.count is None else args.start + args.count
        if not 0 <= args.start < end <= n:
            parser.error(f"Invalid range for a split of size {n}")
        rows = []
        with args.output.open("x") as f:
            for i in range(args.start, end):
                row = episode(policy, env, i)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                rows.append(row)
        print(json.dumps(summarize(rows), indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
