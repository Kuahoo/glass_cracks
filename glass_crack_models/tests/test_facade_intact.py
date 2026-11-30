"""plan V7 S3: the intact-façade set keeps reviewed photos with empty labels and is scored as a pane set."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from glass_crack_models.data import facade_intact as F
from glass_crack_models.eval import panes as P


def make_photos(root: Path, names) -> Path:
    root.mkdir(parents=True)
    for n in names:
        cv2.imwrite(str(root / n), np.zeros((32, 48, 3), np.uint8))
    (root / "notes.txt").write_text("not a photo")
    return root


class FacadeIntactTests(unittest.TestCase):
    def build(self, td, review: str, names=("a.jpg", "b.jpg", "c.jpg")):
        root = Path(td)
        src = make_photos(root / "raw", names)
        (root / "review.csv").write_text("file,verdict,reason\n" + review)
        return F.main(["--src", str(src), "--review", str(root / "review.csv"), "--out", str(root / "fi"),
                       "--train-frac", "0"]), root / "fi"

    def test_kept_photos_get_empty_labels_and_dropped_ones_are_left_out(self):
        with tempfile.TemporaryDirectory() as td:
            code, out = self.build(td, "a.jpg,keep,glass\nb.jpg,drop,damaged\nc.jpg,keep,glass\n")
            self.assertEqual(code, 0)
            self.assertEqual(sorted(p.name for p in (out / "test/images").iterdir()), ["a.jpg", "c.jpg"])
            self.assertEqual((out / "test/labels/a.txt").read_text(), "")
            with patch.object(P.paths, "data_root", return_value=Path(td)), \
                    patch.dict(P.PANE_SETS, {"facade_intact": "fi/test"}, clear=True):
                items = P.load_pane_sets()["facade_intact"]
            self.assertEqual([it["panes"] for it in items], [[], []])
            maps = {it["name"]: np.zeros((32, 48), np.uint8) for it in items}
            maps[items[0]["name"]][5:20, 5:20] = 255                     # one false alarm on one photo
            s = P.pane_summary(items, maps, 0.5, n_boot=10)
            self.assertEqual((s["intact"], s["intact_alarm"], s["outside_fp100"]), (2, 0.5, 50.0))

    def test_every_photo_needs_a_review_row(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "no review row"):
                self.build(td, "a.jpg,keep,glass\n")

    def test_verdict_is_keep_or_drop(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "keep or drop"):
                self.build(td, "a.jpg,keep,x\nb.jpg,maybe,x\nc.jpg,keep,x\n")

    def test_large_photos_are_scaled_down_and_small_ones_kept(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "raw"
            src.mkdir()
            cv2.imwrite(str(src / "big.jpg"), np.zeros((300, 600, 3), np.uint8))
            cv2.imwrite(str(src / "small.jpg"), np.zeros((40, 50, 3), np.uint8))
            (root / "review.csv").write_text("file,verdict,reason\nbig.jpg,keep,x\nsmall.jpg,keep,x\ngone.jpg,drop,x\n")
            F.main(["--src", str(src), "--review", str(root / "review.csv"), "--out", str(root / "fi"), "--max-side", "120",
                    "--train-frac", "0"])
            self.assertEqual(cv2.imread(str(root / "fi/test/images/big.jpg")).shape[:2], (60, 120))
            self.assertEqual(cv2.imread(str(root / "fi/test/images/small.jpg")).shape[:2], (40, 50))

    def test_building_keys_and_groups(self):
        self.assertEqual(F.building_key("File:GER Ingolstadt, Auf der Schanz 029.jpg"), "ger ingolstadt auf der schanz")
        self.assertEqual(F.building_key("File:20051026215DR Dresden Gläserne Manufaktur.jpg"), "dresden gläserne manufaktur")
        self.assertEqual(F.building_key("File:Am Opernhaus (28) (53678630942).jpg"), "am opernhaus")
        keys = {"a": "dresden ammonstraße world trade center", "b": "ger dresden world trade center",
                "c": "torp shopping mall glass facade", "d": "torp shopping mall west part", "e": "kunsthaus bregenz"}
        g = F.building_groups(keys)
        self.assertEqual(g["a"], g["b"])
        self.assertEqual(g["c"], g["d"])
        self.assertNotEqual(g["a"], g["e"])

    def test_split_keeps_each_building_on_one_side(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            names = [f"p{i}.jpg" for i in range(40)]
            src = make_photos(root / "raw", names)
            (root / "review.csv").write_text("file,verdict,reason\n" + "".join(f"{n},keep,x\n" for n in names))
            # two photos per building
            (root / "src.csv").write_text("file,commons_title\n" + "".join(
                f"{n},File:{chr(97 + i // 2) * 4} tower plaza.jpg\n" for i, n in enumerate(names)))
            F.main(["--src", str(src), "--review", str(root / "review.csv"), "--out", str(root / "fi"),
                    "--sources", str(root / "src.csv"), "--train-frac", "0.5"])
            train = {p.name for p in (root / "fi/train/images").iterdir()}
            test = {p.name for p in (root / "fi/test/images").iterdir()}
            self.assertEqual(len(train | test), 40)
            self.assertFalse(train & test)
            self.assertTrue(train and test)
            for i in range(0, 40, 2):
                self.assertEqual(f"p{i}.jpg" in train, f"p{i + 1}.jpg" in train)

    def test_registered_as_a_pane_set(self):
        self.assertEqual(P.PANE_SETS["facade_intact"], "extras/facade_intact/test")


if __name__ == "__main__":
    unittest.main()
