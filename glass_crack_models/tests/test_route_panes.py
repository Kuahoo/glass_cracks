"""Crack-specialist routing (plan V7 S5). Run: python -m unittest glass_crack_models.tests.test_route_panes"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from glass_crack_models.eval import panes as pane_eval
from glass_crack_models.eval import route_panes as R


def u8(a):
    return np.clip(np.round(np.asarray(a, np.float32) * 255), 0, 255).astype(np.uint8)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((40, 40), np.float32)
        self.base[2:8, 2:8] = 0.9          # base region (36 px), above its threshold 0.4
        self.base[20:26, 20:26] = 0.03     # faint base response under specialist region B
        self.spec = np.zeros((40, 40), np.float32)
        self.spec[20:26, 20:26] = 0.8      # region B: base faintly agrees
        self.spec[30:36, 2:8] = 0.8        # region C: base silent

    def test_no_specialist_reproduces_base(self):
        out = R.route(u8(self.base), 0.4, None, 0.5, 0.05)
        np.testing.assert_array_equal(out, u8(self.base).astype(np.float32) / 255)

    def test_lift_never_lowers_base_and_clears_threshold(self):
        out = R.route(u8(self.base), 0.4, u8(self.spec), 0.5, 0.0)
        self.assertTrue((out >= u8(self.base).astype(np.float32) / 255).all())
        self.assertGreaterEqual(out[32, 4], 0.4)       # region C now above the base threshold
        self.assertLess(out[12, 12], 0.4)              # untouched background stays below

    def test_gate_zero_is_union(self):
        keep = R.gated_specialist(self.spec, 0.5, self.base, 0.0)
        self.assertTrue(keep[22, 22] and keep[32, 4])

    def test_gate_keeps_only_regions_base_supports(self):
        keep = R.gated_specialist(self.spec, 0.5, self.base, 0.02)
        self.assertTrue(keep[22, 22])      # base max 0.03 >= 0.02
        self.assertFalse(keep[32, 4])      # base max 0 < 0.02
        keep = R.gated_specialist(self.spec, 0.5, self.base, 0.05)
        self.assertFalse(keep[22, 22])

    def test_specialist_below_its_threshold_ignored(self):
        keep = R.gated_specialist(self.spec * 0.5, 0.5, self.base, 0.0)  # 0.4 < 0.5
        self.assertFalse(keep.any())

    def test_route_adds_pane_hit(self):
        pane = [np.array([[30, 2], [36, 2], [36, 8], [30, 8]], float)[:, ::-1] / 40]  # covers region C (x 2-8, y 30-36)
        alone = pane_eval.pane_record(R.route(u8(self.base), 0.4, None, 0.5, 0), pane, 0.4, ["crack"])
        union = pane_eval.pane_record(R.route(u8(self.base), 0.4, u8(self.spec), 0.5, 0), pane, 0.4, ["crack"])
        self.assertEqual((alone["hits"], union["hits"]), (0, 1))

    def test_score_combo_reads_caches_and_thresholds(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for run, m, thr in (("B_s0", self.base, 0.4), ("S_s0", self.spec, 0.5)):
                (d / run / "cache").mkdir(parents=True)
                (d / run / "summary.json").write_text(json.dumps({"meta": {"threshold": thr},
                                                                  "operating_point": {"threshold": thr}}))
                np.savez_compressed(d / run / "cache" / "panes_facade_intact.npz", img=u8(m))
            items = {"facade_intact": [{"name": "img", "panes": [], "kinds": None}]}
            alone = R.score_combo(d / "B_s0", None, 0.0, items, None)
            union = R.score_combo(d / "B_s0", d / "S_s0", 0.0, items, None)
            gated = R.score_combo(d / "B_s0", d / "S_s0", 0.02, items, None)
            self.assertEqual(alone["facade:outside_fp100"], 100.0)   # 1 base region on an intact image
            self.assertEqual(union["facade:outside_fp100"], 300.0)   # + regions B and C
            self.assertEqual(gated["facade:outside_fp100"], 200.0)   # + region B only


if __name__ == "__main__":
    unittest.main()
