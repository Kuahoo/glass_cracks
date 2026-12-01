"""Track D (plan V6, R1): Mask R-CNN heads, targets and predictor routing. No COCO download (coco=False)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from glass_crack_models.infer.predictors import MaskRcnnPredictor, load_predictor
from glass_crack_models.train import train_maskrcnn as T

NAMES = ["bubble", "crack", "inclusion", "scratch"]


def synthetic_target():
    m = np.zeros((T.IMGSZ, T.IMGSZ), bool)
    m[100:110, 50:300] = True
    return T.make_target([m, np.zeros_like(m)], [1, 3])


class HeadTests(unittest.TestCase):
    def test_iterative_head_outputs_112(self):
        head = T.IterativeUpMaskPredictor(256, 5)
        self.assertEqual(tuple(head(torch.zeros(2, 256, 14, 14)).shape), (2, 5, 112, 112))

    def test_point_head_shapes(self):
        head = T.PointHead(256, 5)
        self.assertEqual(tuple(head(torch.zeros(3, 256, 7), torch.zeros(3, 5, 7)).shape), (3, 5, 7))

    def test_fine_features_are_read_at_the_right_image_point(self):
        # feature value = image x of the cell centre, so sampling must return the point's own image x
        h = w = 40
        fmap = ((torch.arange(w).float() + 0.5) * T.FINE_STRIDE).expand(1, 1, h, w).contiguous()
        boxes = [torch.tensor([[20.0, 30.0, 100.0, 70.0]])]
        uv = torch.tensor([[[0.25, 0.5], [0.5, 0.5], [0.75, 0.5]]])
        got = T.sample_fine(fmap, boxes, uv)[0, 0]
        self.assertTrue(torch.allclose(got, torch.tensor([40.0, 60.0, 80.0]), atol=1e-4))

    def test_uncertain_cells_pick_logits_nearest_zero(self):
        logits = torch.full((1, 1, 4, 4), 5.0)
        logits[0, 0, 1, 2] = 0.1
        idx, uv = T.uncertain_cells(logits, 1)
        self.assertEqual(idx.tolist(), [[1 * 4 + 2]])
        self.assertTrue(torch.allclose(uv, torch.tensor([[[2.5 / 4, 1.5 / 4]]])))

    def test_point_refine_masks_come_out_224_and_pasted(self):
        torch.manual_seed(0)
        model = T.build_model(4, "point_refine", coco=False).eval()
        model.roi_heads.score_thresh = 0.0
        feats = {"0": torch.rand(1, 256, 16, 16)}
        boxes = [torch.tensor([[4.0, 4.0, 40.0, 30.0], [10.0, 10.0, 60.0, 60.0]])]
        coarse = torch.randn(2, 5, 28, 28)
        out = model.roi_heads.refine(feats, coarse, boxes, torch.tensor([1, 2]))
        self.assertEqual(tuple(out.shape), (2, 1, 224, 224))
        with torch.no_grad():
            res = model([torch.rand(3, T.IMGSZ, T.IMGSZ)])[0]
        self.assertEqual(tuple(res["masks"].shape[1:]), (1, T.IMGSZ, T.IMGSZ))

    def test_unknown_head_rejected(self):
        with self.assertRaises(ValueError):
            T.build_model(4, "nope", coco=False)


class TargetTests(unittest.TestCase):
    def test_empty_masks_dropped_and_labels_shifted(self):
        t = synthetic_target()
        self.assertEqual(t["labels"].tolist(), [2])  # crack (1) -> 2; the empty scratch mask is dropped
        self.assertEqual(t["boxes"].tolist(), [[50.0, 100.0, 300.0, 110.0]])

    def test_no_instances(self):
        t = T.make_target([], [])
        self.assertEqual(tuple(t["boxes"].shape), (0, 4))


class LossTests(unittest.TestCase):
    def test_finite_loss_for_both_heads(self):
        torch.manual_seed(0)
        for head in T.MASK_HEADS:
            model = T.build_model(4, head, coco=False)
            model.train()
            losses = model([torch.rand(3, T.IMGSZ, T.IMGSZ)], [synthetic_target()])
            self.assertEqual("loss_mask_point" in losses, head == "point_refine")
            total = sum(losses.values())
            self.assertTrue(torch.isfinite(total), head)
            total.backward()


class PredictorTests(unittest.TestCase):
    def test_score_maps_and_routing(self):
        for head in ("iterative_up", "point_refine"):
            with self.subTest(head=head):
                self.check_predictor(head)

    def check_predictor(self, head):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            model = T.build_model(4, head, coco=False)
            torch.save({"model": model.state_dict(), "config": {"mask_head": head}, "classes": NAMES},
                       d / "best.pth")
            (d / "experiment.json").write_text(json.dumps({"track": "D"}))
            pred = load_predictor(d / "best.pth", "cpu")
            self.assertIsInstance(pred, MaskRcnnPredictor)
            self.assertEqual(pred.eval_classes, ["linear_defect", "crack"])
            maps = pred.predict_batch([np.zeros((T.IMGSZ, T.IMGSZ, 3), np.uint8)])[0]
            self.assertEqual(maps["linear_defect"].shape, (T.IMGSZ, T.IMGSZ))
            self.assertTrue(((maps["crack"] >= 0) & (maps["crack"] <= 1)).all())


if __name__ == "__main__":
    unittest.main()
