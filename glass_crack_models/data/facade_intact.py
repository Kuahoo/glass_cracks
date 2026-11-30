"""Build the intact-façade false-alarm test set (plan V7 S3) from reviewed photos.

    python -m glass_crack_models.data.facade_intact --src raw/wikimedia/intact \
        --review docs/audit/facade_intact_review.csv [--dry-run]

Copies every photo the review marks `keep` to DATA_ROOT/extras/facade_intact/test/images, with an empty label
file each (no damage), so the pane metrics report outside FP/100 and intact alarm on it. Test only: never
trained on, never used to pick a checkpoint or a threshold. Photos are scaled down to --max-side (default 1920 px,
the size the Commons photos were fetched at) so every photo shows panes at a similar scale, then scored in 640 px
tiles like every other set.

Split by building (plan V7 F2): kept photos are grouped by building (Commons title with dates, counters and
photo ids removed; a photo without a source row is its own group), and whole groups go to train/ with
probability --train-frac (fixed hash, so the split never changes). test/ is the false-alarm guard; train/ is
only ever used as hard negatives (E15). --train-frac 0 puts everything in test/.

The review CSV (file, verdict keep|drop, reason) must cover every photo in --src;
it may also list photos that were reviewed but never downloaded. Sources and licences of the Commons photos are in
docs/audit/facade_intact_sources.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from glass_crack_models import paths
from glass_crack_models.data.rasterize import IMAGE_EXTS

MAX_SIDE = 1920
TRAIN_FRAC = 0.35
_NOISE = re.compile(r"\b(?:dsc|img|imgp|p)?[_ -]?\d[\w-]*|\(\d+\)|panoramio|unsplash\b.*|flickr\b.*|\bjpe?g\b")


def building_key(title: str) -> str:
    """'File:GER Ingolstadt, Auf der Schanz 029.jpg' -> 'ger ingolstadt auf der schanz': the title without the
    file prefix, extension, dates, counters and photo ids, so shots of one building share a key."""
    t = title.removeprefix("File:").rsplit(".", 1)[0].lower().replace("_", " ")
    t = _NOISE.sub(" ", t)
    words = re.findall(r"[^\W\d_]+", t)
    return " ".join(words[:5]) or title


def same_building(a: str, b: str) -> bool:
    """Two title keys name one building: same first three words, or more than half their words shared."""
    wa, wb = a.split(), b.split()
    if len(wa) < 3 or len(wb) < 3:
        return a == b
    return wa[:3] == wb[:3] or len(set(wa) & set(wb)) / len(set(wa) | set(wb)) > 0.5


def building_groups(keys: dict[str, str]) -> dict[str, str]:
    """{file: title key} -> {file: group}, joining keys that name one building (union-find; the group is
    its alphabetically first key, so it does not depend on file order)."""
    uniq = sorted(set(keys.values()))
    parent = {k: k for k in uniq}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(uniq):
        for b in uniq[i + 1:]:
            if same_building(a, b):
                ra, rb = root(a), root(b)
                parent[max(ra, rb)] = min(ra, rb)
    return {f: root(k) for f, k in keys.items()}


def split_of(key: str, train_frac: float) -> str:
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < train_frac else "test"


def read_titles(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {r["file"]: r["commons_title"] for r in csv.DictReader(f)}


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
    ap.add_argument("--sources", type=Path, default=Path("docs/audit/facade_intact_sources.csv"),
                    help="file -> commons_title, for the building groups")
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC, help="share of building groups in train/")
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
    titles = read_titles(paths.resolve(args.sources))
    group = building_groups({p.name: building_key(titles[p.name]) if p.name in titles else p.stem for p in keep})
    split = {n: split_of(g, args.train_frac) for n, g in group.items()}
    report = {"sources": [str(s) for s in args.src], "review": str(args.review), "photos": len(photos),
              "kept": len(keep), "dropped": {p.name: review[p.name]["reason"] for p in photos if p not in keep},
              "reviewed_not_in_src": len(set(review) - set(names)),
              "train_frac": args.train_frac, "groups": len(set(group.values())),
              "split": {k: sum(v == k for v in split.values()) for k in ("train", "test")},
              "split_groups": {k: len({group[n] for n in split if split[n] == k}) for k in ("train", "test")},
              "train_files": sorted(n for n in split if split[n] == "train")}
    print(json.dumps({k: v for k, v in report.items() if k not in ("dropped", "train_files")}, indent=1))
    if args.dry_run:
        return 0
    shutil.rmtree(out, ignore_errors=True)
    for sp in ("train", "test"):
        (out / sp / "images").mkdir(parents=True)
        (out / sp / "labels").mkdir(parents=True)
    for p in keep:
        copy_scaled(p, out / split[p.name] / "images" / p.name, args.max_side)
        (out / split[p.name] / "labels" / f"{p.stem}.txt").write_text("")
    (out / "data.yaml").write_text(
        "# facade_intact: intact glass facades (plan V7 S3, F2); empty labels. test/ = false-alarm guard;\n"
        "# train/ = other buildings, hard negatives only (E15). Never select a checkpoint or threshold on either.\n"
        "train: train/images\nval: test/images\ntest: test/images\nnc: 1\nnames: ['broken_glass']\n")
    (out / "build_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out} ({report['split']['test']} test, {report['split']['train']} train images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
