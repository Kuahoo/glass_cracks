"""plan V6 R2: tile_cubit --src tiles a YOLO-seg facade folder (all classes, ids kept) and routes broken_glass to panes."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from glass_crack_models.data import tile_cubit
from glass_crack_models.infer.predictors import eval_class_sources


def facade_set(root: Path) -> Path:
    """One 2048x1536 photo with a broken pane on the left third, and one small intact 400x500 photo."""
    d = root / "train"
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir(parents=True)
    cv2.imwrite(str(d / "images" / "big.jpg"), np.full((1536, 2048, 3), 128, np.uint8))
    (d / "labels" / "big.txt").write_text("0 0.05 0.05 0.30 0.05 0.30 0.95 0.05 0.95\n")
    cv2.imwrite(str(d / "images" / "small.jpg"), np.full((400, 500, 3), 90, np.uint8))
    (d / "labels" / "small.txt").write_text("")
    (root / "data.yaml").write_text("train: train/images\nnames: ['broken_glass']\n")
    return root


class TileFacadeTests(unittest.TestCase):
    def test_src_tiles_keep_ids_clip_polygons_and_keep_small_negatives(self):
        with tempfile.TemporaryDirectory() as td:
            src, out = facade_set(Path(td) / "src"), Path(td) / "out"
            tile_cubit.main(["--src", str(src), "--splits", "train", "--out", str(out), "--workers", "1",
                             "--neg-frac", "0"])
            labels = {p.stem: p.read_text() for p in (out / "train" / "labels").iterdir()}
            self.assertIn("small_w500_x0_y0", labels)  # smaller than every window: one tile, kept although empty
            self.assertEqual(cv2.imread(str(out / "train" / "images" / "small_w500_x0_y0.jpg")).shape[:2], (500, 500))
            big = [t for n, t in labels.items() if n.startswith("big_")]
            self.assertTrue(big and all(t for t in big))  # neg-frac 0: only tiles touching the pane survive
            for t in big:
                for ln in t.splitlines():
                    c, *xy = ln.split()
                    self.assertEqual(c, "0")
                    self.assertTrue(all(0 <= float(v) <= 1 for v in xy))
            self.assertEqual(yaml.safe_load((out / "data.yaml").read_text())["names"], ["broken_glass"])

    def test_broken_glass_feeds_pane_map_only(self):
        src = eval_class_sources(["bubble", "crack", "inclusion", "scratch", "broken_glass"])
        self.assertEqual(src, {"linear_defect": [1, 3], "crack": [1], "pane": [1, 3, 4]})
        self.assertNotIn("pane", eval_class_sources(["bubble", "crack", "inclusion", "scratch"]))

    def test_make_infer_reads_the_requested_class(self):
        from glass_crack_models.eval.run_eval import make_infer

        class Fake:
            eval_classes = ["linear_defect", "crack", "pane"]

            def predict_batch(self, tiles):
                return [{"linear_defect": np.zeros(t.shape[:2], np.float32), "crack": np.zeros(t.shape[:2], np.float32),
                         "pane": np.ones(t.shape[:2], np.float32)} for t in tiles]

        img = np.zeros((300, 400, 3), np.uint8)
        self.assertEqual(make_infer(Fake())(img).max(), 0)
        self.assertEqual(make_infer(Fake(), cls="pane")(img).min(), 1)

    def test_agdd_class_pane_needs_a_broken_glass_model(self):
        from unittest.mock import MagicMock, patch

        from glass_crack_models.eval import run_eval
        self.assertEqual(run_eval.build_parser().parse_args(["--checkpoint", "x", "--exp-id", "E"]).agdd_class,
                         "linear_defect")
        four_class = MagicMock(eval_classes=["linear_defect", "crack"])
        with tempfile.TemporaryDirectory() as td, patch.object(run_eval, "load_predictor", return_value=four_class):
            args = run_eval.build_parser().parse_args(["--checkpoint", str(Path(td) / "ck.pth"), "--exp-id", "E7_panemap",
                                                       "--out", td, "--agdd-class", "pane"])
            with self.assertRaisesRegex(SystemExit, "model has only"):
                run_eval.run(args)


if __name__ == "__main__":
    unittest.main()
