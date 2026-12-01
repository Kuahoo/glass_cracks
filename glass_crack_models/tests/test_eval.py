"""Toy-case tests for the evaluator. Run: python -m unittest discover -s glass_crack_models/tests -t ."""
import unittest

import cv2
import numpy as np

from glass_crack_models.eval import agdd as A
from glass_crack_models.eval import metrics as M
from glass_crack_models.eval.bootstrap import cluster_bootstrap
from glass_crack_models.eval.match import match, pair_stats
from glass_crack_models.eval.regions import extract_regions, region_from_mask, suppress_small


def line_mask(h, w, p0, p1, thickness=3):
    m = np.zeros((h, w), np.uint8)
    cv2.line(m, p0, p1, 1, thickness)
    return m.astype(bool)


def box_mask(h, w, x0, y0, x1, y1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


class RegionTests(unittest.TestCase):
    def test_min_area_filter(self):
        s = np.zeros((64, 64), np.float32)
        s[2:6, 2:8] = 0.9    # 24 px: kept
        s[20:23, 20:27] = 0.9  # 21 px: dropped
        regs = extract_regions(s, 0.5)
        self.assertEqual([r.area for r in regs], [24])
        sup = suppress_small(s, 0.5)
        self.assertEqual(int((sup >= 0.5).sum()), 24)

    def test_eight_connectivity_and_score(self):
        s = np.zeros((32, 32), np.float32)
        for i in range(30):
            s[i, i] = 0.6
        s[10, 10] = 0.95
        regs = extract_regions(s, 0.5, min_area=1)
        self.assertEqual(len(regs), 1)
        self.assertAlmostEqual(regs[0].score, 0.95, places=5)


class MatchTests(unittest.TestCase):
    def test_identical(self):
        g = region_from_mask(line_mask(100, 100, (10, 10), (90, 80)))
        m = match([g], [g])
        self.assertEqual((m.tp, m.fp, m.fn), (1, 0, 0))

    def test_thin_offset_matches_leniently_not_strictly(self):
        gt = region_from_mask(line_mask(100, 100, (10, 50), (90, 50), 3))
        pr = region_from_mask(line_mask(100, 100, (10, 56), (90, 56), 3))  # disjoint, gap < 2 x 3 px dilation
        iou, near = pair_stats(pr, gt)
        self.assertEqual(iou, 0.0)
        self.assertGreater(near, 0)
        self.assertEqual(match([pr], [gt]).tp, 1)
        self.assertEqual(match([pr], [gt], strict=True).tp, 0)

    def test_far_apart(self):
        gt = region_from_mask(box_mask(100, 100, 0, 0, 10, 10))
        pr = region_from_mask(box_mask(100, 100, 50, 50, 60, 60))
        m = match([pr], [gt])
        self.assertEqual((m.tp, m.fp, m.fn), (0, 1, 1))

    def test_one_to_one_greedy_by_score(self):
        gt = region_from_mask(box_mask(100, 100, 10, 10, 30, 30))
        hi = region_from_mask(box_mask(100, 100, 12, 12, 30, 30), score=0.9)
        lo = region_from_mask(box_mask(100, 100, 10, 10, 28, 28), score=0.4)
        m = match([lo, hi], [gt])
        self.assertEqual((m.tp, m.fp, m.fn), (1, 1, 0))
        self.assertEqual(m.pairs[0][0], 1)  # the high-score prediction took the GT

    def test_merged_prediction_credits_touching_gts(self):
        a, b = line_mask(100, 100, (10, 50), (50, 50)), line_mask(100, 100, (50, 50), (90, 20))
        gts = [region_from_mask(a), region_from_mask(b)]
        pr = region_from_mask(a | b)
        for strict in (False, True):
            m = match([pr], gts, strict=strict)
            self.assertEqual((m.tp, m.tp_pred, m.fp, m.fn), (2, 1, 0, 0))

    def test_nested_gt_is_credited(self):
        outer = region_from_mask(box_mask(100, 100, 10, 10, 60, 20))
        inner = region_from_mask(box_mask(100, 100, 20, 12, 30, 18))
        m = match([outer], [outer, inner])
        self.assertEqual((m.tp, m.tp_pred, m.fp, m.fn), (2, 1, 0, 0))

    def test_neighbour_gt_not_stolen(self):
        a = region_from_mask(box_mask(100, 100, 10, 10, 40, 14))
        b = region_from_mask(box_mask(100, 100, 10, 16, 40, 20))  # 2 px gap: touches after dilation
        m = match([a, b], [a, b])
        self.assertEqual((m.tp, m.tp_pred, m.fp, m.fn), (2, 2, 0, 0))

    def test_blob_touching_two_gts_credits_one(self):
        gts = [region_from_mask(box_mask(100, 100, 10, 10, 14, 14)), region_from_mask(box_mask(100, 100, 80, 80, 84, 84))]
        blob = region_from_mask(box_mask(100, 100, 12, 12, 82, 82))  # IoU with the GT union is tiny
        m = match([blob], gts)
        self.assertEqual((m.tp, m.tp_pred, m.fp, m.fn), (1, 1, 0, 1))

    def test_strict_iou_half(self):
        gt = region_from_mask(box_mask(100, 100, 0, 0, 20, 20))
        pr = region_from_mask(box_mask(100, 100, 0, 0, 20, 12))  # IoU 0.6
        self.assertEqual(match([pr], [gt], strict=True).tp, 1)
        pr2 = region_from_mask(box_mask(100, 100, 0, 0, 20, 8))  # IoU 0.4: lenient only
        self.assertEqual(match([pr2], [gt], strict=True).tp, 0)
        self.assertEqual(match([pr2], [gt]).tp, 1)


class MetricTests(unittest.TestCase):
    def test_record_and_slices(self):
        h = w = 64
        gt = region_from_mask(box_mask(h, w, 5, 5, 25, 10))
        s = np.zeros((h, w), np.float32)
        s[5:10, 5:25] = 0.9
        s[40:50, 40:50] = 0.8  # FP
        rec = M.image_record(s, [gt], 0.5, "linear")
        self.assertEqual((rec["tp"], rec["fp"], rec["fn"]), (1, 1, 0))
        neg = M.image_record(s, [], 0.5, "unannotated")
        summ = M.summarize([rec, neg])
        self.assertAlmostEqual(summ["recall"], 1.0)
        self.assertAlmostEqual(summ["precision"], 1 / 4)  # 1 TP; 1 FP + 2 FP on the negative image
        self.assertAlmostEqual(summ["fp100"], 150.0)
        self.assertAlmostEqual(summ["fp100_unannotated"], 200.0)
        self.assertTrue(np.isnan(summ["fp100_negdefect"]))
        self.assertGreater(summ["cldice"], 0.0)

    def test_pixel_metrics(self):
        h = w = 64
        gt = region_from_mask(box_mask(h, w, 5, 5, 25, 10))  # 100 px
        perfect = np.zeros((h, w), np.float32)
        perfect[5:10, 5:25] = 0.9
        s = M.summarize([M.image_record(perfect, [gt], 0.5, "linear")])
        for k in M.PX_STATS:
            self.assertAlmostEqual(s[k], 1.0, msg=k)
        disjoint = np.zeros((h, w), np.float32)
        disjoint[40:45, 40:60] = 0.9  # 100 px, no overlap
        s = M.summarize([M.image_record(disjoint, [gt], 0.5, "linear")])
        self.assertEqual((s["px_precision"], s["px_recall"], s["px_f1"]), (0.0, 0.0, 0.0))
        self.assertAlmostEqual(s["px_accuracy"], 1 - 200 / (h * w))
        self.assertAlmostEqual(s["px_miou"], (0 + (h * w - 200) / (h * w)) / 2)
        half = np.zeros((h, w), np.float32)
        half[5:10, 5:15] = 0.9  # 50 px inside the GT
        s = M.summarize([M.image_record(half, [gt], 0.5, "linear")])
        self.assertAlmostEqual(s["px_precision"], 1.0)
        self.assertAlmostEqual(s["px_recall"], 0.5)
        self.assertAlmostEqual(s["px_f1"], 2 / 3)

    def test_tolerance_and_width(self):
        """plan V7 P1: a mask one px fatter than its label is matched within tolerance and shows as width."""
        h = w = 64
        gt = region_from_mask(box_mask(h, w, 10, 30, 50, 31))   # 40 x 1 px line
        fat = np.zeros((h, w), np.float32)
        fat[29:32, 10:50] = 0.9                                   # same line, 3 px wide
        s = M.summarize([M.image_record(fat, [gt], 0.5, "linear")])
        self.assertAlmostEqual(s["px_precision"], 1 / 3)
        self.assertAlmostEqual(s["px_precision_tol"], 1.0)
        self.assertAlmostEqual(s["px_recall_tol"], 1.0)
        self.assertAlmostEqual(s["px_f1_tol"], 1.0)
        self.assertGreater(s["pred_width"], 2.5)
        self.assertAlmostEqual(s["gt_width"], 1.0, delta=0.1)
        far = np.zeros((h, w), np.float32)
        far[50:53, 10:50] = 0.9                                   # 20 px away: a real false alarm
        s = M.summarize([M.image_record(far, [gt], 0.5, "linear")])
        self.assertEqual((s["px_precision_tol"], s["px_recall_tol"]), (0.0, 0.0))

    def test_pixel_metrics_tolerate_old_records(self):
        self.assertTrue(np.isnan(M.px_precision_tol({"inter": 3})))
        self.assertTrue(np.isnan(M.px_f1({"inter": 3})))

    def test_crack_counts(self):
        h = w = 64
        crack = region_from_mask(box_mask(h, w, 5, 5, 25, 10), label=1)
        scratch = region_from_mask(box_mask(h, w, 40, 40, 60, 45), label=3)
        s = np.zeros((h, w), np.float32)
        s[5:10, 5:25] = 0.9
        rec = M.image_record(s, [crack, scratch], 0.5, "linear", crack_label=1)
        self.assertEqual((rec["gt_crack"], rec["tp_crack"], rec["fn"]), (1, 1, 1))

    def test_merged_prediction_precision_counts_predictions(self):
        h = w = 100
        a, b = line_mask(h, w, (10, 50), (50, 50)), line_mask(h, w, (50, 50), (90, 20))
        s = np.zeros((h, w), np.float32)
        s[a | b] = 0.9
        s[5:10, 80:95] = 0.8  # FP
        summ = M.summarize([M.image_record(s, [region_from_mask(a), region_from_mask(b)], 0.5, "linear")])
        self.assertAlmostEqual(summ["recall"], 1.0)
        self.assertAlmostEqual(summ["precision"], 0.5)  # 1 matched prediction, 1 FP


class BootstrapTests(unittest.TestCase):
    def test_constant_groups_give_degenerate_ci(self):
        recs = [{"tp": 1, "fn": 1} for _ in range(10)]
        pt, lo, hi = cluster_bootstrap(recs, list(range(10)), M.recall, n=200)
        self.assertEqual((pt, lo, hi), (0.5, 0.5, 0.5))

    def test_clusters_are_resampled_whole(self):
        # Two groups: 9 near-duplicates all hit, 1 image missed. Cluster resampling sees 2 units,
        # so the CI is much wider than if the 10 images were treated as independent.
        recs = [{"tp": 1, "fn": 0}] * 9 + [{"tp": 0, "fn": 1}]
        _, lo_c, hi_c = cluster_bootstrap(recs, [0] * 9 + [1], M.recall, n=2000)
        _, lo_i, hi_i = cluster_bootstrap(recs, list(range(10)), M.recall, n=2000)
        self.assertGreater(hi_c - lo_c, hi_i - lo_i)
        self.assertLessEqual(lo_c, 0.9)
        self.assertGreaterEqual(hi_c, 0.9)

    def test_seeded(self):
        rng = np.random.default_rng(1)
        recs = [{"tp": int(rng.integers(0, 3)), "fn": int(rng.integers(0, 3))} for _ in range(40)]
        g = [i // 3 for i in range(40)]
        self.assertEqual(cluster_bootstrap(recs, g, M.recall, n=300), cluster_bootstrap(recs, g, M.recall, n=300))


class AgddTests(unittest.TestCase):
    def _img(self, classes, boxes, obbs):
        return A.AgddImage("t/x", {}, classes, np.array(boxes, float).reshape(-1, 4),
                           [np.array(o, float) for o in obbs], 640, 640)

    def test_box_iou(self):
        self.assertAlmostEqual(A.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_thin_diagonal_hits_via_oriented_box(self):
        # GT: a long diagonal crack; its axis-aligned box is huge, the thin prediction's box IoU is low
        # only if it covers part; the oriented box rule still matches it.
        obb = [[95, 105], [105, 95], [505, 495], [495, 505]]
        img = self._img([2], [[95, 95, 505, 505]], [obb])
        pred = region_from_mask(line_mask(640, 640, (100, 100), (250, 250), 3), score=0.9)
        self.assertLess(A.box_iou((pred.x0, pred.y0, pred.x1, pred.y1), img.boxes[0]), 0.3)
        rec, matched = A.eval_view([pred], img)
        self.assertEqual((rec["tp"], rec["fp"], rec["fn"], rec["tp_crack"]), (1, 0, 0, 1))
        self.assertEqual(matched, {0})

    def test_nonlinear_confusion(self):
        img = self._img([0, 1], [[10, 10, 60, 60], [300, 300, 400, 310]],
                        [[[10, 10], [60, 10], [60, 60], [10, 60]], [[300, 300], [400, 300], [400, 310], [300, 310]]])
        pred = region_from_mask(box_mask(640, 640, 12, 12, 58, 58), score=0.8)
        rec, _ = A.eval_view([pred], img)
        self.assertEqual((rec["tp"], rec["fp"], rec["fn"], rec["confusions"], rec["gt"]), (0, 1, 1, 1, 1))

    def test_in_box_scores_per_view(self):
        from glass_crack_models.eval import agdd_box_scores as B
        img = self._img([2, 1, 3], [[100, 100, 200, 110], [300, 300, 400, 310], [500, 500, 520, 520]],
                        [[[100, 100], [200, 100], [200, 110], [100, 110]], [[300, 300], [400, 300], [400, 310], [300, 310]],
                         [[500, 500], [520, 500], [520, 520], [500, 520]]])
        a = np.zeros((640, 640), np.uint8)
        a[105, 150], a[305, 350], a[600, 600] = 200, 100, 50
        b = np.zeros((640, 640), np.uint8)
        b[105, 150], b[510, 510] = 20, 255   # the spot box (class 3) is not GT and not "outside"
        boxes, outside = B.box_rows("r", [img], {"images/t/x": a, "image/t/x": b})
        got = {(x["view"], x["class"]): round(x["in_box_max"], 3) for x in boxes}
        self.assertEqual(got, {("images", "crack"): 0.784, ("images", "scratches"): 0.392,
                               ("image", "crack"): 0.078, ("image", "scratches"): 0.0})
        self.assertEqual({o["view"]: round(o["outside_max"], 3) for o in outside}, {"images": 0.196, "image": 0.0})
        rows = {(r["boxes"], r["view"]): r for r in B.summarize(boxes, outside, thr=0.3)}
        self.assertEqual(rows[("crack", "images")]["n"], 1)
        self.assertEqual(rows[("crack", "images")]["share_at_thr"], 1.0)
        self.assertEqual(rows[("crack", "image")]["share_at_thr"], 0.0)
        self.assertEqual(rows[("linear", "image")]["share_image_below_images"], 1.0)


def sweep(points):
    return [{"thr": t, "recall": r, "precision": p, "f1": 2 * r * p / (r + p) if r + p else 0.0, "fp100": fp}
            for t, r, p, fp in points]


class CompareRunsTests(unittest.TestCase):
    def test_recall_at_precision_and_ap(self):
        from glass_crack_models.eval import compare_runs as C
        rows = sweep([(0.1, 0.9, 0.6, 80.0), (0.3, 0.8, 0.85, 30.0), (0.5, 0.6, 0.9, 20.0), (0.9, 0.0, float("nan"), 0.0)])
        r = C.recall_at_precision(rows, 0.85)
        self.assertEqual((r["recall"], r["thr"], r["fp100"]), (0.8, 0.3, 30.0))
        self.assertEqual(C.recall_at_precision(rows, 0.95)["recall"], 0.0)
        # step envelope: 0.6 * 0.9 + 0.2 * 0.85 + 0.1 * 0.6
        self.assertAlmostEqual(C.pr_auc(rows), 0.54 + 0.17 + 0.06)

    def test_ap_ignores_runs_with_no_predictions(self):
        from glass_crack_models.eval import compare_runs as C
        self.assertEqual(C.pr_auc(sweep([(0.5, 0.0, float("nan"), 0.0)])), 0.0)

    def test_aggregate_mean_sd(self):
        from glass_crack_models.eval import compare_runs as C
        agg = C.aggregate([{"run": "E1_s0", "exp_id": "E1", "seed": 0, "x": 0.7},
                           {"run": "E1_s1", "exp_id": "E1", "seed": 1, "x": 0.9},
                           {"run": "E3_s0", "exp_id": "E3", "seed": 0, "x": 0.5}])
        m, sd, n = agg["E1"]["x"]
        self.assertAlmostEqual(m, 0.8)
        self.assertAlmostEqual(sd, 0.1414, places=4)
        self.assertEqual(n, 2)
        self.assertEqual(agg["E3"]["x"][2], 1)

    def test_gate_plan_v7_rule(self):
        """curtainwall_tzb_v2 in-scope recall decides; curtainwall_v2 recall (mostly holes) and AGDD are shown only;
        guards on glass recall and the FP rates of both pane sets and facade_intact (S3); a run missing a gated
        metric is incomplete."""
        from glass_crack_models.eval import compare_runs as C

        def exp(cw, tzb, r85=0.876, fp=4.7, fp_tzb=4.7, agdd=0.379, fp_intact=20.0):
            return {"panes_curtainwall_v2_pane_recall": (cw, 0.014, 3), "panes_curtainwall_tzb_v2_pane_recall_inscope": (tzb, 0.018, 3),
                    "test_recall@p0.85": (r85, 0.011, 3), "panes_curtainwall_v2_outside_fp100": (fp, 0.7, 3),
                    "panes_curtainwall_tzb_v2_outside_fp100": (fp_tzb, 1.0, 3),
                    "agdd_images_crack_recall@op": (agdd, 0.103, 3),
                    "panes_facade_intact_outside_fp100": (fp_intact, 3.0, 3)}
        agg = {"E13": exp(0.113, 0.856),
               "only_tzb_up": exp(0.113, 0.900, agdd=0.1),        # tzb rises, AGDD falls: adopt
               "v2_down": exp(0.050, 0.900),                       # tzb rises, holes set falls: still adopt
               "only_v2_up": exp(0.300, 0.850),                    # only the holes set rises: reject
               "noisy": exp(0.300, 0.900, fp_tzb=9.0),             # recall bought with tzb false alarms: reject
               "glass_worse": exp(0.300, 0.900, r85=0.80),         # merged glass recall falls: reject
               "intact_noisy": exp(0.113, 0.900, fp_intact=40.0),  # alarms on intact façades: reject
               "no_intact": {k: v for k, v in exp(0.1, 0.9).items() if "facade_intact" not in k},
               "no_tzb": {k: v for k, v in exp(0.3, 0.9).items() if "tzb" not in k},   # not re-scored on v2
               "old_tzb_only": {**{k: v for k, v in exp(0.3, 0.9).items() if "tzb" not in k},
                                "panes_curtainwall_tzb_pane_recall": (0.9, 0.02, 3)}}
        rows = {ln.split(" | ")[0].strip("| "): ln for ln in C.gate(agg, "E13").splitlines()
                if ln.startswith("| ") and not ln.startswith("| Experiment") and not ln.startswith("|---")}
        want = {"only_tzb_up": "**adopt**", "v2_down": "**adopt**", "only_v2_up": "reject", "noisy": "reject",
                "glass_worse": "reject", "intact_noisy": "reject", "no_intact": "incomplete", "no_tzb": "incomplete",
                "old_tzb_only": "incomplete"}
        for name, verdict in want.items():
            self.assertTrue(rows[name].endswith(f"{verdict} |"), (name, rows[name]))
        self.assertNotIn("E13", rows)
        with self.assertRaises(SystemExit):
            C.gate(agg, "E99")


class ResultsCsvTests(unittest.TestCase):
    def test_reevaluation_replaces_row(self):
        import csv
        import tempfile
        from pathlib import Path
        from glass_crack_models.eval.run_eval import append_results
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "results.csv"
            base = {"exp_id": "E1", "seed": 0, "checkpoint_sha256": "abc", "limit": "", "test_recall": 0.7}
            append_results(base, p)
            append_results({**base, "seed": 1, "checkpoint_sha256": "def"}, p)
            append_results({**base, "test_recall": 0.8, "notes": "rescored"}, p)
            append_results({**base, "checkpoint_sha256": "new"}, p)
            with p.open() as f:
                rows = list(csv.DictReader(f))
        self.assertEqual([(r["seed"], r["checkpoint_sha256"], r["test_recall"]) for r in rows],
                         [("1", "def", "0.7"), ("0", "abc", "0.8"), ("0", "new", "0.7")])
        self.assertEqual(rows[1]["notes"], "rescored")



class PaneTests(unittest.TestCase):
    """Curtain-wall pane-level test (plan V5, 2.1): one 100x100 image, pane = left half."""
    PANE = np.array([[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]])

    def record(self, line_x):
        from glass_crack_models.eval.panes import pane_record
        score = line_mask(100, 100, (line_x, 10), (line_x, 90)).astype(np.float32)
        return pane_record(score, [self.PANE], 0.5)

    def test_line_inside_the_pane_is_a_hit(self):
        r = self.record(20)
        self.assertEqual((r["hits"], r["outside"], r["alarms"]), (1, 0, 0))

    def test_line_outside_every_pane_counts_as_outside(self):
        r = self.record(80)
        self.assertEqual((r["hits"], r["outside"]), (0, 1))

    def test_intact_image_with_a_prediction_is_an_alarm(self):
        from glass_crack_models.eval.panes import pane_record, stats
        r = pane_record(line_mask(100, 100, (50, 10), (50, 90)).astype(np.float32), [], 0.5)
        self.assertEqual((r["intact"], r["alarms"]), (1, 1))
        self.assertEqual(stats(r)["intact_alarm"], 1.0)

    def test_labels_read_polygons_and_boxes(self):
        import tempfile
        from pathlib import Path
        from glass_crack_models.eval.panes import read_panes
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.txt"
            f.write_text("0 0.1 0.1 0.4 0.1 0.4 0.4\n0 0.5 0.5 0.2 0.2\n")
            polys = read_panes(f)
            self.assertEqual([len(q) for q in polys], [3, 4])
            np.testing.assert_allclose(polys[1][0], [0.4, 0.4])
            self.assertEqual(read_panes(Path(d) / "missing.txt"), [])

    def test_summary_and_compare_columns(self):
        from glass_crack_models.eval import compare_runs as C
        from glass_crack_models.eval.panes import pane_summary
        items = [{"name": "a", "panes": [self.PANE]}, {"name": "b", "panes": []}]
        maps = {"a": (line_mask(100, 100, (20, 10), (20, 90)) * 255).astype(np.uint8),
                "b": np.zeros((100, 100), np.uint8)}
        s = pane_summary(items, maps, 0.5, n_boot=50)
        self.assertEqual((s["pane_recall"], s["outside_fp100"], s["intact_alarm"]), (1.0, 0.0, 0.0))
        row = C.run_metrics({"meta": {"exp_id": "E7", "seed": 0}, "panes": {"curtainwall": s}}, [0.85])
        self.assertEqual(row["panes_curtainwall_pane_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
