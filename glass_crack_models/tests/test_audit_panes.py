"""plan V7 S1′: the audited curtain-wall set (damage type as class) and pane recall per damage type."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from glass_crack_models.data import audit_panes as A
from glass_crack_models.eval import panes as P

BOX = "0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4"
FIELDS = ["sheet", "cell", "image_id", "instance", "class_id", "kind", "area_px", "source", "verdict", "damage"]


def make_set(root: Path) -> Path:
    src = root / "curtainwall_test"
    for d in ("test/images", "test/labels"):
        (src / d).mkdir(parents=True)
    for name, lines in {"a": [BOX, BOX, BOX], "b": [BOX], "c": [], "d": [BOX]}.items():
        cv2.imwrite(str(src / "test/images" / f"{name}.jpg"), np.zeros((64, 64, 3), np.uint8))
        (src / "test/labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    return src


def decisions(root: Path, rows) -> Path:
    path = root / "dec.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for img, inst, verdict, damage in rows:
            w.writerow({"sheet": 1, "cell": 1, "image_id": img, "instance": inst, "class_id": 0, "kind": "polygon",
                        "area_px": 1, "source": f"x/test/images/{img}.jpg", "verdict": verdict, "damage": damage})
    return path


class AuditPanesTests(unittest.TestCase):
    ROWS = [("a", 0, "ok", "hole"), ("a", 1, "delete", "none"), ("a", 2, "redraw", "both"), ("b", 0, "delete", ""),
            ("d", 0, "ok", "crack")]

    def run_build(self, td, redraws):
        root = Path(td)
        src = make_set(root)
        (root / "redraws.json").write_text(json.dumps(redraws))
        code = A.main(["--decisions", str(decisions(root, self.ROWS)), "--redraws", str(root / "redraws.json"),
                       "--src", str(src), "--out", str(root / "v2")])
        return code, root / "v2"

    def test_build_keeps_ok_and_redrawn_with_damage_class_and_deletes_the_rest(self):
        with tempfile.TemporaryDirectory() as td:
            poly = [[[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]]]
            code, out = self.run_build(td, {"test/a#2": {"class_id": 0, "polygons": poly}})
            self.assertEqual(code, 0)
            a = (out / "test/labels/a.txt").read_text().splitlines()
            self.assertEqual([ln.split()[0] for ln in a], ["3", "2"])          # hole kept; old "both" redraw -> partial
            self.assertEqual(a[1].split()[1:3], ["0.500000", "0.500000"])
            self.assertEqual((out / "test/labels/b.txt").read_text(), "")     # all outlines deleted: intact
            self.assertEqual((out / "test/labels/d.txt").read_text().split()[0], "0")  # crack
            self.assertEqual(len(list((out / "test/images").iterdir())), 4)
            self.assertIn("names: ['crack', 'shattered', 'partial', 'hole']", (out / "data.yaml").read_text())
            self.assertTrue((out / "data.yaml").read_text().startswith("# v2: audited curtainwall_test "))

    def test_drop_emptied_leaves_out_images_whose_outlines_were_all_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = make_set(root)
            (root / "redraws.json").write_text(json.dumps({"test/a#2": {"class_id": 0, "polygons": [[[0.5, 0.5], [0.9, 0.5], [0.9, 0.9]]]}}))
            A.main(["--decisions", str(decisions(root, self.ROWS)), "--redraws", str(root / "redraws.json"),
                    "--src", str(src), "--out", str(root / "v2"), "--drop-emptied"])
            kept = sorted(p.stem for p in (root / "v2/test/images").iterdir())
            self.assertEqual(kept, ["a", "c", "d"])      # b (all deleted) dropped; c (never labelled) kept
            self.assertEqual(json.loads((root / "v2/audit_report.json").read_text())["dropped_emptied"], 1)

    def test_pending_redraw_stops_the_build(self):
        with tempfile.TemporaryDirectory() as td:
            code, out = self.run_build(td, {})
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())

    def test_kept_pane_needs_a_damage_type(self):
        rows = [{"image_id": "a", "instance": "0", "verdict": "ok", "damage": "", "split": "test"}]
        with self.assertRaisesRegex(ValueError, "damage"):
            A.audited_lines([BOX], rows, {})


class PaneKindTests(unittest.TestCase):
    def test_recall_per_damage_type(self):
        panes = [np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]),
                 np.array([[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]])]
        score = np.zeros((100, 100), np.float32)
        score[15:35, 15:35] = 1.0                       # only the first (hole) pane is hit
        items = [{"name": "x", "panes": panes, "kinds": ["hole", "shattered"]}]
        s = P.pane_summary(items, {"x": (score * 255).astype(np.uint8)}, 0.5, n_boot=20)
        self.assertEqual((s["pane_recall_hole"], s["pane_recall_shattered"]), (1.0, 0.0))
        self.assertEqual((s["panes_hole"], s["panes_shattered"]), (1, 1))
        self.assertEqual((s["pane_recall_inscope"], s["panes_inscope"]), (0.0, 1))   # hole is not in scope

    def test_no_inscope_recall_without_damage_types(self):
        panes = [np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]])]
        s = P.pane_summary([{"name": "x", "panes": panes}], {"x": np.zeros((100, 100), np.uint8)}, 0.5, n_boot=5)
        self.assertNotIn("pane_recall_inscope", s)

    def test_kind_names_and_classes_from_the_set(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "set"
            (root / "test").mkdir(parents=True)
            (root / "data.yaml").write_text("names: ['hole', 'shattered', 'both']\n")
            self.assertEqual(P.pane_kind_names(root / "test"), ["hole", "shattered", "both"])
            lbl = root / "l.txt"
            lbl.write_text("2 0.1 0.1 0.4 0.1 0.4 0.4\n0 0.5 0.5 0.2 0.2\n")
            self.assertEqual(P.read_pane_classes(lbl), [2, 0])
            self.assertEqual(len(P.read_panes(lbl)), 2)
            (root / "data.yaml").write_text("names: ['broken_glass']\n")
            self.assertIsNone(P.pane_kind_names(root / "test"))


if __name__ == "__main__":
    unittest.main()
