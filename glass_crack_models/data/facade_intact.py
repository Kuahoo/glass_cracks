"""Build the intact-façade false-alarm test set (plan V7 S3) from reviewed photos.

    python -m glass_crack_models.data.facade_intact --src raw/wikimedia/intact \
        --review docs/audit/facade_intact_review.csv [--dry-run]

Copies every photo the review marks `keep` to DATA_ROOT/extras/facade_intact/test/images, with an empty label
file each (no damage), so the pane metrics report outside FP/100 and intact alarm on it. Test only: never
trained on, never used to pick a checkpoint or a threshold. Photos are scaled down to --max-side (default 1920 px,
the size the Commons photos were fetched at) so every photo shows panes at a similar scale, then scored in 640 px
tiles like every other set. The review CSV (file, verdict keep|drop, reason) must cover every photo in --src;
it may also list photos that were reviewed but never downloaded. Sources and licences of the Commons photos are in
docs/audit/facade_intact_sources.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from glass_crack_models import paths
from glass_crack_models.data.rasterize import IMAGE_EXTS

MAX_SIDE = 1920


def copy_scaled(src: Path, dst: Path, max_side: int) -> None:
    """Copy a photo, upright (EXIF orientation applied) and scaled so its long side is at most max_side."""
    from PIL import Image, ImageOps
    with Image.open(src) as im:
        if max(im.size) <= max_side and im.getexif().get(274, 1) == 1:
            shutil.copy2(src, dst)
            return
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(dst, quality=92)


def read_review(path: Path) -> dict[str, dict]:
    with path.open(newline="") as f:
        rows = {r["file"]: r for r in csv.DictReader(f)}
    bad = {k: r["verdict"] for k, r in rows.items() if r["verdict"] not in ("keep", "drop")}
    if bad:
        raise ValueError(f"verdict must be keep or drop: {bad}")
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, nargs="+", default=[Path("raw/wikimedia/intact"), Path("raw/wikimedia_commons")])
    ap.add_argument("--review", type=Path, default=Path("docs/audit/facade_intact_review.csv"))
    ap.add_argument("--out", type=Path, default=None, help="Default DATA_ROOT/extras/facade_intact")
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or paths.data_root() / "extras/facade_intact"
    review = read_review(paths.resolve(args.review))

    photos = [p for src in args.src for p in sorted(paths.resolve(src).iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    names = Counter(p.name for p in photos)
    if dup := sorted(n for n, c in names.items() if c > 1):
        raise ValueError(f"same file name in several --src folders: {dup[:5]}")
    if missing := sorted(set(names) - set(review)):
        raise ValueError(f"{len(missing)} photos have no review row, e.g. {missing[:5]}")
    keep = [p for p in photos if review[p.name]["verdict"] == "keep"]
    report = {"sources": [str(s) for s in args.src], "review": str(args.review), "photos": len(photos),
              "kept": len(keep), "dropped": {p.name: review[p.name]["reason"] for p in photos if p not in keep},
              "reviewed_not_in_src": len(set(review) - set(names))}
    print(json.dumps(report, indent=1))
    if args.dry_run:
        return 0
    shutil.rmtree(out, ignore_errors=True)
    (out / "test/images").mkdir(parents=True)
    (out / "test/labels").mkdir(parents=True)
    for p in keep:
        copy_scaled(p, out / "test/images" / p.name, args.max_side)
        (out / "test/labels" / f"{p.stem}.txt").write_text("")
    (out / "data.yaml").write_text(
        "# facade_intact: intact glass facades (plan V7 S3); empty labels, false alarms only; test only\n"
        "train: test/images\nval: test/images\ntest: test/images\nnc: 1\nnames: ['broken_glass']\n")
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out} ({len(keep)} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
