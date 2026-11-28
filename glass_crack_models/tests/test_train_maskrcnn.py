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
        for head in ("stock", "iterative_up"):
            model = T.build_model(4, head, coco=False)
            model.train()
            losses = model([torch.rand(3, T.IMGSZ, T.IMGSZ)], [synthetic_target()])
            total = sum(losses.values())
            self.assertTrue(torch.isfinite(total), head)
            total.backward()


class PredictorTests(unittest.TestCase):
    def test_score_maps_and_routing(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            model = T.build_model(4, "iterative_up", coco=False)
            torch.save({"model": model.state_dict(), "config": {"mask_head": "iterative_up"}, "classes": NAMES},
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
