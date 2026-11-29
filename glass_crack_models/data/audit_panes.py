"""Build the audited curtain-wall pane test set (plan V7, S1′) from the verdict_ui decisions.

    python -m glass_crack_models.data.audit_panes --decisions docs/audit/cw_decisions.csv \
        --redraws docs/audit/cw_redraws.json [--dry-run]

Reads DATA_ROOT/extras/curtainwall_test/test and writes DATA_ROOT/extras/curtainwall_test_v2/test (test only,
never trained on). Per outline, from the decisions CSV (label_audit_sheet.py instances_index.csv + `verdict`
+ `damage`):
  ok       kept
  delete   removed (collage strip, border outline, intact window)
  redraw   replaced by the polygon(s) saved by scripts/redraw_ui.py; without one the build stops (pending)
A kept pane's class id is its damage type, so the pane metrics can report recall per type:
  0 hole (glass missing)   1 shattered (cracked glass still in the frame)   2 both
Every image is copied; one whose outlines were all deleted becomes an intact image.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from glass_crack_models import paths
from glass_crack_models.data.apply_audit import read_decisions, read_redraws, redraw_key
from glass_crack_models.data.rasterize import image_paths, label_path_for

DAMAGE_NAMES = ["hole", "shattered", "both"]


def audited_lines(lines: list[str], rows: list[dict], redraws: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(label lines with damage class ids, pending redraw keys) for one image."""
    lines = [ln for ln in lines if ln.strip()]
    by_inst = {int(r["instance"]): r for r in rows}
    if set(by_inst) != set(range(len(lines))):
        raise ValueError(f"{rows[0]['image_id']}: decisions cover outlines {sorted(by_inst)}, label has {len(lines)}")
    out, pending = [], []
    for i, ln in enumerate(lines):
        r = by_inst[i]
        if r["verdict"] == "delete":
            continue
        dmg = (r.get("damage") or "").strip().lower()
        if dmg not in DAMAGE_NAMES:
            raise ValueError(f"{r['image_id']} outline {i}: kept ({r['verdict']}) but damage is {dmg!r}")
        cls = str(DAMAGE_NAMES.index(dmg))
        if r["verdict"] == "ok":
            out.append(" ".join([cls] + ln.split()[1:]))
        elif r["verdict"] == "redraw":
            key = redraw_key(r["split"], r["image_id"], i)
            entry = redraws.get(key)
            if not entry:
                pending.append(key)
                continue
            if any(len(p) < 3 for p in entry["polygons"]) or not entry["polygons"]:
                raise ValueError(f"{key}: redraw needs polygons of at least 3 points")
            out += [" ".join([cls] + [f"{v:.6f}" for pt in p for v in pt]) for p in entry["polygons"]]
        else:
            raise ValueError(f"{r['image_id']} outline {i}: verdict {r['verdict']!r} is not ok, delete or redraw")
    return out, pending


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", type=Path, default=Path("docs/audit/cw_decisions.csv"))
    ap.add_argument("--redraws", type=Path, default=Path("docs/audit/cw_redraws.json"))
    ap.add_argument("--src", type=Path, default=None, help="Default DATA_ROOT/extras/curtainwall_test")
    ap.add_argument("--out", type=Path, default=None, help="Default DATA_ROOT/extras/curtainwall_test_v2")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    src = args.src or paths.data_root() / "extras/curtainwall_test"
    out = args.out or paths.data_root() / "extras/curtainwall_test_v2"
    decisions = {img: rows for (_, img), rows in read_decisions(paths.resolve(args.decisions)).items()}
    redraws = read_redraws(paths.resolve(args.redraws))

    stats, pending, labels = Counter(), [], {}
    for img in image_paths(src / "test"):
        lbl = label_path_for(img)
        lines = lbl.read_text().splitlines() if lbl.exists() else []
        rows = decisions.pop(img.stem, [])
        kept, wait = audited_lines(lines, rows, redraws) if rows else ([ln for ln in lines if ln.strip()], [])
        if lines and not rows:
            raise ValueError(f"{img.name}: {len(lines)} outlines but no decisions")
        pending += wait
        labels[img] = kept
        stats["images"] += 1
        stats["panes"] += len(kept)
        stats["intact_images"] += not kept
        stats.update(DAMAGE_NAMES[int(ln.split()[0])] for ln in kept)
    if decisions:
        raise ValueError(f"decisions for images not in {src}: {sorted(decisions)[:5]}")
    stats.update(Counter(f"verdict_{r['verdict']}" for rows in read_decisions(paths.resolve(args.decisions)).values()
                         for r in rows))
    report = {"source": str(src), "decisions": str(args.decisions), "redraw_pending": pending, **stats}
    print(json.dumps(report, indent=1))
    if pending:
        print(f"{len(pending)} redraws pending: run scripts/redraw_ui.py --decisions {args.decisions} --redraws {args.redraws}")
        return 1
    if args.dry_run:
        return 0
    shutil.rmtree(out, ignore_errors=True)
    (out / "test/images").mkdir(parents=True)
    (out / "test/labels").mkdir(parents=True)
    for img, kept in labels.items():
        shutil.copy2(img, out / "test/images" / img.name)
        (out / "test/labels" / f"{img.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""))
    (out / "data.yaml").write_text(
        "# curtainwall_test_v2: audited curtainwall_test (plan V7 S1′), class = damage type; test only\n"
        f"train: test/images\nval: test/images\ntest: test/images\nnc: {len(DAMAGE_NAMES)}\nnames: {DAMAGE_NAMES}\n")
    (out / "audit_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
