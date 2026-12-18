"""Synthetic, CPU-only check of task-level labels and stopping."""

import json

import numpy as np

from .evaluate import Controller
from .sessions import convert


class Corridor:
    """Unobstructed straight-line geometry for this example only."""

    @property
    def pf(self):
        return self

    def is_navigable(self, p):
        return True

    def path(self, src, dst):
        a, b = np.asarray(src), np.asarray(dst)
        return float(np.linalg.norm(a - b)), [a, b]


def synthetic():
    return {
        "scene": "example",
        "episode_id": "demo",
        "session_id": "demo",
        "success": {"gt": True},
        "instruction": "Find the blue chair.",
        "goal": [0.0, 0.0, -4.0],
        "events": [
            {
                "kind": "act" if i % 3 else "pose",
                "source": "tool",
                "text": "Walk forward.",
                "position": [0.0, 0.0, -0.25 * i],
                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
            for i in range(13)
        ],
    }


def main():
    row = convert(synthetic(), Corridor())[0]
    steps = row["steps"]
    ctrl = Controller()
    print(
        json.dumps(
            {
                "task": row["instruction"],
                "nodes": len(row["path"]),
                "observations": len(steps),
                "trainable": sum(s["train"] for s in steps),
                "terminal_nodes": [s["node"] for s in steps if s.get("arrived")],
                "two_zero_predictions": [ctrl.step([[0.0, 0.0, 0.0]] * 8) for _ in range(2)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
