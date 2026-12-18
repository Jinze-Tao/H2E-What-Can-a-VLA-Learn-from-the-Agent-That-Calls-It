"""Inspect a single set of four RGB observations with the standalone waypoint VLA."""

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import Controller, load_policy


def main():
    import torch

    from .runtime import load_frame

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="Directory with both LoRA and action head")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--instruction", default="Find the blue armchair.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--probe", action="store_true", help="Use blank inputs to check loading")
    inputs.add_argument("--views", nargs=4, metavar=("FRONT", "RIGHT", "BACK", "LEFT"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    if args.probe:
        images = [np.zeros((512, 512, 3), dtype=np.uint8) for _ in range(4)]
    else:
        images = [load_frame(p) for p in args.views]
    if any(image.shape != (512, 512, 3) for image in images):
        parser.error("Use 512 x 512 RGB images")
    agent = load_policy(args.base, args.adapter, device=args.device, merge=args.merge)
    with torch.inference_mode():
        waypoints = agent.act(images, args.instruction)
    command = Controller().step(waypoints)
    print(
        json.dumps(
            {
                "probe": args.probe,
                "waypoints": np.asarray(waypoints).tolist(),
                "first_command": np.asarray(command).tolist(),
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
