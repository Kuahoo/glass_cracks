"""Apply the E8 crack/scratch label audit (plan V5, 2.2) to a copy of the 4-class glass core.

    python -m glass_crack_models.data.apply_audit --decisions docs/audit/e8_decisions.csv [--dry-run]

The decisions CSV is label_audit_sheet.py's instances_index.csv (any splits concatenated) plus a
`verdict` column, and `new_class` where needed:
  ok        no change
  relabel   the instance's class becomes `new_class` (default: crack <-> scratch)
  delete    the instance is removed (not a defect)
  redraw    reported only; fix that polygon by hand in the copy
`instance` is the annotation's position among the label file's lines; `class_id` must still match.

Writes DATA_ROOT/processed/glass_merged_seg_<version> (images hard-linked) and its linear twin with the
weighting lists, then prints what changed. Train and score on it with GLASS_LABELS=<version>.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from glass_crack_models import paths
from glass_crack_models.data.relabel_classes import SPLITS, _link_or_copy, build_linear, write_weighting_lists
from glass_crack_models.protocol import LINEAR_NAMES, MERGED_NAMES

SWAP = {1: 3, 3: 1}  # crack <-> scratch
VERDICTS = ("ok", "relabel", "delete", "redraw")


def read_decisions(path: Path) -> dict[tuple[str, str], list[dict]]:
    """{(split, image_id): [decision rows]}; split is taken from the indexed source path (<split>/images/<file>)."""
    out = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = (r.get("verdict") or "").strip().lower()
            if v not in VERDICTS:
                raise ValueError(f"{r.get('image_id')} instance {r.get('instance')}: verdict {v!r} not in {VERDICTS}")
            split = r.get("split") or Path(r["source"]).parent.parent.name
            out[(split, r["image_id"])].append({**r, "verdict": v})
    return out


def apply_to_lines(lines: list[str], rows: list[dict]) -> list[str]:
    """Label lines after the verdicts for one image (line positions refer to the original file)."""
    lines = [ln for ln in lines if ln.strip()]
    drop = set()
    for r in rows:
        i, cls = int(r["instance"]), int(r["class_id"])
        tok = lines[i].split()
        if int(float(tok[0])) != cls:
            raise ValueError(f"{r['image_id']} instance {i}: label says class {tok[0]}, decision says {cls}")
        if r["verdict"] == "relabel":
            new = int(r["new_class"]) if r.get("new_class") not in (None, "") else SWAP[cls]
            lines[i] = " ".join([str(new)] + tok[1:])
        elif r["verdict"] == "delete":
            drop.add(i)
    return [ln for i, ln in enumerate(lines) if i not in drop]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--version", default="v2", help="Suffix of the corrected copy (GLASS_LABELS value)")
    ap.add_argument("--dry-run", action="store_true", help="Report the changes without writing the copy")
    args = ap.parse_args(argv)

    src, dst = paths.merged_dir(""), paths.merged_dir(args.version)
    decisions = read_decisions(args.decisions)
    counts = Counter(r["verdict"] for rows in decisions.values() for r in rows)
    by_split = Counter(split for (split, _), rows in decisions.items() for r in rows if r["verdict"] in ("relabel", "delete"))
    redraw = [f"{split}/{img} #{r['instance']}" for (split, img), rows in decisions.items() for r in rows if r["verdict"] == "redraw"]
    if not args.dry_run:
        shutil.rmtree(dst, ignore_errors=True)
        for split in SPLITS:
            (dst / split / "images").mkdir(parents=True)
            (dst / split / "labels").mkdir(parents=True)
            for img in sorted((src / split / "images").iterdir()):
                _link_or_copy(img, dst / split / "images" / img.name)
                lf = src / split / "labels" / (img.stem + ".txt")
                lines = lf.read_text(encoding="utf-8").splitlines() if lf.exists() else []
                if (split, img.stem) in decisions:
                    lines = apply_to_lines(lines, decisions[(split, img.stem)])
                (dst / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        shutil.copy2(src / "manifest.csv", dst / "manifest.csv")
        build_linear(dst, paths.linear_dir(args.version))
        write_weighting_lists(dst, MERGED_NAMES)
        write_weighting_lists(paths.linear_dir(args.version), LINEAR_NAMES)
    report = {"verdicts": dict(counts), "changed_by_split": dict(by_split), "redraw": redraw,
              "out": str(dst), "dry_run": args.dry_run}
    if not args.dry_run:
        (dst / "audit_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if by_split.get("test"):
        print(f"test labels changed: re-score every reported checkpoint with GLASS_LABELS={args.version} before comparing")


if __name__ == "__main__":
    main()
