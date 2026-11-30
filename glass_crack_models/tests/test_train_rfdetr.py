import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from glass_crack_models.train import train_rfdetr as T


def fake_merged(root: Path, n_train: int = 20, n_valid: int = 10) -> Path:
    """Minimal glass_merged_seg: image/label stubs, data_all.yaml and a balanced list repeating the first image."""
    for split, n in (("train", n_train), ("valid", n_valid)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        for i in range(n):
            (root / split / "images" / f"{split}{i:02d}.jpg").write_bytes(b"img")
            (root / split / "labels" / f"{split}{i:02d}.txt").write_text("1 0.1 0.1 0.9 0.1 0.9 0.9\n")
    (root / "data_all.yaml").write_text("names: [bubble, crack, inclusion, scratch]\n")
    lines = ["./train/images/train00.jpg"] + [f"./train/images/train{i:02d}.jpg" for i in range(n_train)]
    (root / "train_balanced.txt").write_text("\n".join(lines) + "\n")
    return root


class BuildDatasetTests(unittest.TestCase):
    def build(self, td, **kw):
        src = fake_merged(Path(td) / "src")
        with patch.dict(T.DATASETS, {"merged": lambda: src}):
            return T.build_dataset({"dataset": "merged", "weighting": "balanced"}, Path(td) / "out", **kw)

    def test_balanced_repeats_become_separate_files_and_test_is_left_out(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.build(td)
            imgs = sorted(p.name for p in (out / "train" / "images").iterdir())
            self.assertEqual(len(imgs), 21)
            self.assertIn("train00_w1.jpg", imgs)
            self.assertEqual((out / "train" / "labels" / "train00_w1.txt").read_text(),
                             (out / "train" / "labels" / "train00.txt").read_text())
            self.assertEqual(len(list((out / "valid" / "images").iterdir())), 10)
            self.assertFalse((out / "test").exists())
            self.assertIn("scratch", (out / "data.yaml").read_text())

    def test_smoke_is_a_small_subset_without_repeats(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.build(td, smoke=True)
            imgs = [p.name for p in (out / "train" / "images").iterdir()]
            self.assertEqual(len(imgs), T.SMOKE_TRAIN)
            self.assertFalse(any("_w" in n for n in imgs))
            self.assertEqual(len(list((out / "valid" / "images").iterdir())), T.SMOKE_VALID)

    def test_missing_weighting_list_names_the_fix(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(FileNotFoundError, "relabel_classes"):
                T.train_images(Path(td), "balanced")


def fake_proxy(root: Path, layout: str, n_train: int = 30) -> Path:
    """A one-class proxy set in either Ultralytics layout; returns its data.yaml."""
    for split, n in (("train", n_train), ("val", 4)):
        img_dir, lbl_dir = ((root / split / "images", root / split / "labels") if layout == "split_first"
                            else (root / "images" / split, root / "labels" / split))
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for i in range(n):
            (img_dir / f"{split}{i:02d}.jpg").write_bytes(b"img")
            (lbl_dir / f"{split}{i:02d}.txt").write_text(f"0 0.1 0.1 0.9 0.1 0.{i % 9 + 1} 0.9\n")
    y = root / "data.yaml"
    sub = ("train/images", "val/images") if layout == "split_first" else ("images/train", "images/val")
    y.write_text(f"train: {sub[0]}\nval: {sub[1]}\nnames:\n  0: crack\n")
    return y


class ProxyDataTests(unittest.TestCase):
    def test_data_key_links_both_layouts_with_their_labels(self):
        for layout in ("split_first", "images_first"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as td:
                y = fake_proxy(Path(td) / "proxy", layout)
                out = T.build_dataset({"data": str(y), "dataset": "merged"}, Path(td) / "out")
                self.assertEqual(len(list((out / "train" / "images").iterdir())), 30)
                self.assertEqual((out / "train" / "labels" / "train03.txt").read_text(), "0 0.1 0.1 0.9 0.1 0.4 0.9\n")
                self.assertEqual(len(list((out / "valid" / "images").iterdir())), 4)
                self.assertIn("crack", (out / "data.yaml").read_text())

    def test_subsample_is_capped_and_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            y = fake_proxy(Path(td) / "proxy", "split_first")
            runs = [sorted(p.name for p in (T.build_dataset({"data": str(y), "subsample": 7}, Path(td) / f"o{i}")
                                            / "train" / "images").iterdir()) for i in range(2)]
            self.assertEqual(len(runs[0]), 7)
            self.assertEqual(runs[0], runs[1])


class ExtraDataTests(unittest.TestCase):
    """plan V6 R2: extra_data images join train with their ids shifted past the glass classes."""

    def test_extra_images_are_added_with_shifted_ids_and_valid_stays_glass(self):
        with tempfile.TemporaryDirectory() as td:
            src = fake_merged(Path(td) / "src")
            y = fake_proxy(Path(td) / "facade", "split_first", n_train=6)
            y.write_text(y.read_text().replace("0: crack", "0: broken_glass"))
            cfg = {"dataset": "merged", "weighting": "balanced", "extra_data": [{"data": str(y), "repeat": 2}]}
            with patch.dict(T.DATASETS, {"merged": lambda: src}):
                out = T.build_dataset(cfg, Path(td) / "out")
            data = yaml.safe_load((out / "data.yaml").read_text())
            self.assertEqual(data["names"], ["bubble", "crack", "inclusion", "scratch", "broken_glass"])
            self.assertEqual(data["nc"], 5)
            self.assertEqual(len(list((out / "train" / "images").iterdir())), 21 + 2 * 6)
            # facade train03 shares a name with glass train03, so it lands as the first repeat
            self.assertEqual((out / "train" / "labels" / "train03.txt").read_text(), "1 0.1 0.1 0.9 0.1 0.9 0.9\n")
            self.assertEqual((out / "train" / "labels" / "train03_w1.txt").read_text(), "4 0.1 0.1 0.9 0.1 0.4 0.9\n")
            self.assertEqual(len(list((out / "valid" / "images").iterdir())), 10)

    def test_negatives_add_images_but_no_class(self):
        """plan V7 F2: a negatives set adds crack-free images with empty labels and no class name."""
        with tempfile.TemporaryDirectory() as td:
            src = fake_merged(Path(td) / "src")
            y = fake_proxy(Path(td) / "neg", "split_first", n_train=4)
            for lbl in (y.parent / "train" / "labels").iterdir():
                lbl.write_text("")
            cfg = {"dataset": "merged", "weighting": "balanced", "extra_data": [{"data": str(y), "negatives": True}]}
            with patch.dict(T.DATASETS, {"merged": lambda: src}):
                out = T.build_dataset(cfg, Path(td) / "out")
            data = yaml.safe_load((out / "data.yaml").read_text())
            self.assertEqual(data["names"], ["bubble", "crack", "inclusion", "scratch"])
            self.assertEqual(len(list((out / "train" / "images").iterdir())), 21 + 4)

    def test_negatives_refuse_labelled_images(self):
        with tempfile.TemporaryDirectory() as td:
            src = fake_merged(Path(td) / "src")
            y = fake_proxy(Path(td) / "neg", "split_first", n_train=4)
            cfg = {"dataset": "merged", "weighting": "balanced", "extra_data": [{"data": str(y), "negatives": True}]}
            with patch.dict(T.DATASETS, {"merged": lambda: src}), self.assertRaisesRegex(ValueError, "labelled"):
                T.build_dataset(cfg, Path(td) / "out")

    def test_shift_labels(self):
        self.assertEqual(T.shift_labels("0 0.1 0.2\n\n1 0.3 0.4\n", 4), "4 0.1 0.2\n5 0.3 0.4\n")
        self.assertEqual(T.shift_labels("", 4), "")


class MainTests(unittest.TestCase):
    """main() with RF-DETR and run_eval mocked: config keys reach the right calls."""

    def run_main(self, cfg: dict, td: str, last_ckpt: bytes | None = None):
        if last_ckpt is not None:
            run_dir = Path(td) / "out" / "runs" / "X_s0"
            run_dir.mkdir(parents=True)
            (run_dir / "last.ckpt").write_bytes(last_ckpt)
        y = fake_proxy(Path(td) / "proxy", "split_first")
        cfg_path = Path(td) / "cfg.yaml"
        cfg_path.write_text(json.dumps({"exp_id": "X", "track": "C", "variant": "nano", "data": str(y), "epochs": 3, **cfg}))
        model_cls = MagicMock()

        def fake_train(**kw):
            Path(kw["output_dir"], "checkpoint_best_total.pth").write_bytes(b"ck")
        model_cls.return_value.train.side_effect = fake_train
        with patch.dict(os.environ, {"OUT_ROOT": str(Path(td) / "out")}), \
                patch.object(T, "variant_class", return_value=model_cls), \
                patch("glass_crack_models.eval.run_eval.main") as ev:
            T.main(["--config", str(cfg_path)])
        return model_cls, ev

    def test_pretrain_weights_reach_the_model_and_eval_false_skips_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            model_cls, ev = self.run_main({"pretrain_weights": "${OUT_ROOT}/runs/P/ck.pth", "eval": False}, td)
            self.assertTrue(model_cls.call_args.kwargs["pretrain_weights"].endswith("out/runs/P/ck.pth"))
            self.assertEqual(model_cls.return_value.train.call_args.kwargs["checkpoint_interval"], 3)
            ev.assert_not_called()

    def test_default_scores_with_the_config_pretrain_label(self):
        with tempfile.TemporaryDirectory() as td:
            model_cls, ev = self.run_main({"pretrain": "cubit"}, td)
            self.assertEqual(model_cls.call_args.kwargs, {})
            argv = ev.call_args.args[0]
            self.assertEqual(argv[argv.index("--pretrain") + 1], "cubit")

    def test_truncated_last_ckpt_is_moved_aside_and_the_run_starts_over(self):
        with tempfile.TemporaryDirectory() as td:
            model_cls, _ = self.run_main({"eval": False}, td, last_ckpt=b"PK\x03\x04 cut off")
            run_dir = Path(td) / "out" / "runs" / "X_s0"
            self.assertNotIn("resume", model_cls.return_value.train.call_args.kwargs)
            self.assertTrue((run_dir / "last.ckpt.corrupt").exists())
            self.assertTrue((run_dir / "dataset" / "data.yaml").exists())


class VariantTests(unittest.TestCase):
    def test_unknown_variant(self):
        try:
            import rfdetr  # noqa: F401
        except ImportError:
            self.skipTest("rfdetr not installed")
        self.assertEqual(T.variant_class("large").__name__, "RFDETRSegLarge")
        with self.assertRaises(KeyError):
            T.variant_class("huge")


if __name__ == "__main__":
    unittest.main()
