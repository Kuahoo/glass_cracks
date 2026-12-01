"""Curtain-wall pane-level external test (plan V5, 2.1).

The Roboflow curtain-wall sets label whole broken panes, not crack lines, so they answer two questions
only: does the model fire on real broken curtain-wall glass, and does it raise false alarms on intact
facades (reflections, mullions, sealant)? Never used to pick a checkpoint or a threshold.

    pane_recall     share of GT panes holding >= MIN_REGION_PX predicted pixels at the frozen threshold
    outside_fp100   predicted regions with < MIN_REGION_PX inside any pane, per 100 images
    intact_alarm    share of intact images (empty label file) with any predicted region
    pane_recall_<k> pane recall per pane class, for sets whose data.yaml names several classes
                    (curtainwall_v2, curtainwall_tzb_v2: crack / shattered / partial / hole, plan V7 S1″)
    pane_recall_inscope  pane recall over the IN_SCOPE types together (Elicc's target: cracked glass in the frame)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import yaml

from glass_crack_models import paths
from glass_crack_models.data.rasterize import image_paths, label_path_for, polygon_to_mask
from glass_crack_models.eval.bootstrap import cluster_bootstrap
from glass_crack_models.eval.metrics import div, sum_records
from glass_crack_models.eval.regions import extract_regions, union_mask
from glass_crack_models.protocol import MIN_REGION_PX, spread

PANE_SETS = {"curtainwall": "extras/curtainwall_test/test", "broken_pane": "extras/broken_pane/test",
             "curtainwall_tzb": "extras/curtainwall_tzb/test",      # tiaozhanbei (plan V7); skipped until built
             "curtainwall_v2": "extras/curtainwall_test_v2/test",   # audited curtainwall (plan V7 S1′)
             "curtainwall_tzb_v2": "extras/curtainwall_tzb_v2/test",  # audited curtainwall_tzb (plan V7 S1″)
             "facade_intact": "extras/facade_intact/test"}          # intact glass facades, false alarms (V7 S3)
METRICS = ("pane_recall", "outside_fp100", "intact_alarm")
IN_SCOPE = ("crack", "shattered", "partial")   # damage types Elicc cares about; `hole` is reported only


def read_panes(label: Path) -> list[np.ndarray]:
    """Normalized pane outlines from a YOLO label file: polygons, and 5-token boxes as 4 corners."""
    out = []
    for line in (label.read_text().splitlines() if label.exists() else []):
        c = np.array(line.split()[1:], dtype=np.float64)
        if len(c) == 4:
            cx, cy, w, h = c
            out.append(np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                                 [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]))
        elif len(c) >= 6 and len(c) % 2 == 0:
            out.append(c.reshape(-1, 2))
    return out


def read_pane_classes(label: Path) -> list[int]:
    """Class id of each outline read_panes returns, in the same order."""
    out = []
    for line in (label.read_text().splitlines() if label.exists() else []):
        t = line.split()
        if len(t) == 5 or (len(t) >= 7 and len(t) % 2 == 1):
            out.append(int(float(t[0])))
    return out


def pane_kind_names(root: Path) -> list[str] | None:
    """The set's class names when it has several (pane recall is then also reported per class)."""
    y = root.parent / "data.yaml"
    names = yaml.safe_load(y.read_text()).get("names") if y.exists() else None
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
    return list(names) if names and len(names) > 1 else None


def load_pane_sets(limit: int | None = None) -> dict[str, list[dict]]:
    """{set: [{name, path, panes, kinds}]} for the sets present under DATA_ROOT (missing sets are skipped)."""
    out = {}
    for name, rel in PANE_SETS.items():
        root = paths.data_root() / rel
        if (root / "images").is_dir():
            kinds = pane_kind_names(root)
            out[name] = [{"name": f"{name}/{p.stem}", "path": p, "panes": read_panes(label_path_for(p)),
                          "kinds": [kinds[c] for c in read_pane_classes(label_path_for(p))] if kinds else None}
                         for p in spread(image_paths(root), limit)]
    return out


def pane_record(score_map: np.ndarray, panes: list[np.ndarray], thr: float, kinds: list[str] | None = None) -> dict:
    h, w = score_map.shape
    regions = extract_regions(score_map, thr)
    pred = union_mask(regions, h, w)
    masks = [polygon_to_mask(p, h, w) for p in panes]
    hit = [int((m & pred).sum() >= MIN_REGION_PX) for m in masks]
    any_pane = np.any(masks, axis=0) if masks else np.zeros((h, w), bool)
    rec = {"images": 1, "panes": len(masks), "hits": sum(hit),
           "outside": sum(int((r.mask & any_pane[r.y0:r.y1, r.x0:r.x1]).sum() < MIN_REGION_PX) for r in regions),
           "intact": int(not masks), "alarms": int(not masks and bool(regions))}
    for k, h_ in zip(kinds or [], hit):
        rec[f"panes:{k}"] = rec.get(f"panes:{k}", 0) + 1
        rec[f"hits:{k}"] = rec.get(f"hits:{k}", 0) + h_
    return rec


def stats(s: dict) -> dict:
    return {"pane_recall": div(s["hits"], s["panes"]), "outside_fp100": 100 * div(s["outside"], s["images"]),
            "intact_alarm": div(s["alarms"], s["intact"])}


def pane_summary(items: list[dict], maps: dict, thr: float, n_boot: int) -> dict:
    """Metrics for one set at the frozen threshold; 95% CI on pane recall (each image is its own cluster)."""
    recs = [pane_record(maps[it["name"]].astype(np.float32) / 255.0, it["panes"], thr, it.get("kinds"))
            for it in items]
    if not recs:
        return {}
    total = sum_records(recs)
    out = {**stats(total), **{k: total[k] for k in ("images", "panes", "intact")}}
    _, lo, hi = cluster_bootstrap(recs, [it["name"] for it in items], lambda s: stats(s)["pane_recall"], n=n_boot)
    out["pane_recall_ci"] = [lo, hi]
    for key in sorted(k for k in total if k.startswith("panes:")):
        kind = key.split(":", 1)[1]
        out[f"pane_recall_{kind}"] = div(total[f"hits:{kind}"], total[key])
        out[f"panes_{kind}"] = total[key]
    if n := sum(total.get(f"panes:{k}", 0) for k in IN_SCOPE):
        out["pane_recall_inscope"] = div(sum(total.get(f"hits:{k}", 0) for k in IN_SCOPE), n)
        out["panes_inscope"] = n
    return out
