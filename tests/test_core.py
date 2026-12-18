"""CPU regression tests on generated geometry. No scenes or models required."""

import math
import unittest

import numpy as np

from h2e.demo import Corridor, synthetic
from h2e.evaluate import Controller, summarize
from h2e.geometry import compose_relative
from h2e.sessions import convert, progress_mask
from h2e.uninavid import build


class Waypoints(unittest.TestCase):
    def test_labels_use_task(self):
        ep = convert(synthetic(), Corridor())[0]
        self.assertEqual(ep["instruction"], "Find the blue chair.")
        self.assertTrue(
            all(s.get("instruction", ep["instruction"]) == ep["instruction"] for s in ep["steps"])
        )
        self.assertTrue(any(s["src"] == "tool" and s["train"] for s in ep["steps"]))
        self.assertAlmostEqual(ep["steps"][0]["label"][1][0], 0.25)

    def test_repeat_keeps_node(self):
        ep = convert(synthetic(), Corridor())[0]
        tail = ep["steps"][-2:]
        self.assertEqual([s["node"] for s in tail], [12, 12])
        self.assertEqual([s["t"] for s in tail], [12, 13])
        self.assertTrue(all(s["train"] and not np.any(s["label"]) for s in tail))

    def test_recovery_prefix_is_history(self):
        s = synthetic()
        s["events"][0].update(kind="vla_observe", phase="prefix")
        s["hard_state"] = {"hs_id": "example"}
        e = convert(s, Corridor())[0]
        self.assertEqual(e["source"], "harness_recovery")
        self.assertFalse(e["steps"][0]["train"])
        self.assertTrue(e["steps"][1]["train"])

    def test_no_failed_sessions(self):
        s = synthetic()
        s["success"] = {"gt": False, "default_submit": True}
        self.assertEqual(convert(s, Corridor()), [])

    def test_geodesic_tail(self):
        s = synthetic()
        s["events"] = s["events"][:10]
        e = convert(s, Corridor())[0]
        self.assertEqual(e["end"]["plan"], "extended")
        self.assertEqual(e["steps"][-1]["label_kind"], "geodesic_tail")

    def test_mask_inclusive_window(self):
        d = [5.0] * 8 + [5.25, 7]
        term = [False] * 10
        self.assertTrue(progress_mask(d, term, 0))
        self.assertFalse(progress_mask(d, term, 1))
        term[9] = True
        self.assertTrue(progress_mask(d, term, 1))
        self.assertFalse(progress_mask([1, None], [False, False], 0))

    def test_stop_is_two_consecutive_predictions(self):
        ctrl = Controller()
        w = [[0.0, 0.0, 0.0] for _ in range(8)]
        w[1] = [0.2, 0.0, 0.0]
        for last in (
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, math.pi / 6],
            [0.1, 0.0, 0.1],
        ):
            w[-1] = last
            self.assertEqual(ctrl.step(w), w[1])
        self.assertIsNone(ctrl.step(w))
        with self.assertRaises(ValueError):
            ctrl.step([[float("nan"), 0, 0]] * 8)

    def test_relative_frame(self):
        p, q = compose_relative([0, 0, 0], [1, 0, 0, 0], 1.0, 0.25, math.pi / 2)
        np.testing.assert_allclose(p, [-0.25, 0, -1.0])
        np.testing.assert_allclose(q, [0, 2**-0.5, 0, 2**-0.5])

    def test_discrete_mask_history_padding(self):
        steps = [{"src": "act"}] * 6
        run = {
            "acts": ["forward"] * 5 + ["stop"],
            "assoc": list(range(6)),
            "dists": [4, 4.1, 4.2, 4.3, 4.4, 0.8],
            "end_reason": "end_label",
        }
        samples, blocks, masked = build(steps, run, "harness", "go", "toy.mp4", "demo_{k}")
        self.assertEqual((blocks, masked), (2, 1))
        self.assertEqual(samples[0]["video_end_frame"], 2)
        self.assertEqual(samples[0]["conversations"][1]["value"], "forward stop stop stop")
        run["end_reason"] = "stalled"
        self.assertFalse(build(steps, run, "harness", "go", "toy.mp4", "demo_{k}")[0])

    def test_metrics_denominators(self):
        s = summarize(
            [
                dict(success=1, oracle_success=1, spl=0.6, distance_to_goal=0.5),
                dict(success=0, oracle_success=1, spl=0, distance_to_goal=None),
            ]
        )
        self.assertEqual(s, dict(episodes=2, SR=50, OSR=100, SPL=30, NE=0.5, finite=1))


if __name__ == "__main__":
    unittest.main()
