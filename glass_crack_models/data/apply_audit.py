"""Apply the E8 crack/scratch label audit (plan V5, 2.2) to a copy of the 4-class glass core.

    python -m glass_crack_models.data.apply_audit --decisions docs/audit/e8_decisions.csv [--dry-run]

The decisions CSV is label_audit_sheet.py's instances_index.csv (any splits concatenated) plus a
`verdict` column, and `new_class` where needed:
  ok        no change
  relabel   the instance's class becomes `new_class` (default: crack <-> scratch)
  delete    the instance is removed (not a defect)
  redraw    the instance is replaced by the polygon(s) saved for it in --redraws (scripts/redraw_ui.py);
            without a saved entry it is kept as is and reported as pending
`instance` is the annotation's position among the label file's lines; `class_id` must still match.

The redraws JSON maps "<split>/<image_id>#<instance>" to {"class_id": c, "polygons": [[[x, y], ...], ...]}
in normalised coordinates; one instance may become several polygons, all keeping its class.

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
            out[(split, r["image_id"])].append({**r, "verdict": v, "split": split})
    return out


def redraw_key(split: str, image_id: str, instance) -> str:
    return f"{split}/{image_id}#{int(instance)}"


def read_redraws(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def apply_to_lines(lines: list[str], rows: list[dict], redraws: dict[str, dict] | None = None) -> list[str]:
    """Label lines after the verdicts for one image (line positions refer to the original file)."""
    lines = [ln for ln in lines if ln.strip()]
    drop, replace = set(), {}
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
        elif r["verdict"] == "redraw" and redraws:
            entry = redraws.get(redraw_key(r["split"], r["image_id"], i))
            if entry is None:
                continue
            if int(entry["class_id"]) != cls:
                raise ValueError(f"{r['image_id']} instance {i}: redraw saved for class {entry['class_id']}, label is {cls}")
            if not entry["polygons"] or any(len(p) < 3 for p in entry["polygons"]):
                raise ValueError(f"{r['image_id']} instance {i}: redraw needs polygons of at least 3 points")
            replace[i] = [" ".join([str(cls)] + [f"{v:.6f}" for pt in p for v in pt]) for p in entry["polygons"]]
    out = []
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        out.extend(replace.get(i, [ln]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--redraws", type=Path, default=Path("docs/audit/e8_redraws.json"),
                    help="Polygons saved by scripts/redraw_ui.py (skipped if the file does not exist)")
    ap.add_argument("--version", default="v2", help="Suffix of the corrected copy (GLASS_LABELS value)")
    ap.add_argument("--dry-run", action="store_true", help="Report the changes without writing the copy")
    args = ap.parse_args(argv)

    src, dst = paths.merged_dir(""), paths.merged_dir(args.version)
    missing = [str(src / s / "images") for s in SPLITS if not (src / s / "images").is_dir()]
    if missing:
        raise SystemExit(f"source dataset not found: {', '.join(missing)}\n"
                         f"DATA_ROOT is {paths.data_root()}; on TIDE run `source scripts/tide/env.sh` first.")
    decisions = read_decisions(args.decisions)
    redraws = read_redraws(args.redraws)
    counts = Counter(r["verdict"] for rows in decisions.values() for r in rows)
    redraw_rows = [(split, img, r) for (split, img), rows in decisions.items() for r in rows if r["verdict"] == "redraw"]
    wanted = {redraw_key(s, img, r["instance"]) for s, img, r in redraw_rows}
    stale = sorted(set(redraws) - wanted)
    if stale:
        raise ValueError(f"{args.redraws} has entries for instances not marked redraw: {stale[:5]}")
    redrawn = sorted(k for k in wanted if k in redraws)
    pending = sorted(wanted - set(redraws))
    by_split = Counter(split for (split, _), rows in decisions.items() for r in rows
                       if r["verdict"] in ("relabel", "delete")
                       or (r["verdict"] == "redraw" and redraw_key(split, r["image_id"], r["instance"]) in redraws))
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
                    lines = apply_to_lines(lines, decisions[(split, img.stem)], redraws)
                (dst / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        shutil.copy2(src / "manifest.csv", dst / "manifest.csv")
        build_linear(dst, paths.linear_dir(args.version))
        write_weighting_lists(dst, MERGED_NAMES)
        write_weighting_lists(paths.linear_dir(args.version), LINEAR_NAMES)
    report = {"verdicts": dict(counts), "changed_by_split": dict(by_split),
              "redrawn": redrawn, "redraw_pending": pending,
              "out": str(dst), "dry_run": args.dry_run}
    if not args.dry_run:
        (dst / "audit_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if by_split.get("test"):
        print(f"test labels changed: re-score every reported checkpoint with GLASS_LABELS={args.version} before comparing")


if __name__ == "__main__":
    main()
