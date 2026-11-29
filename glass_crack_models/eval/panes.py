"""Curtain-wall pane-level external test (plan V5, 2.1).

The Roboflow curtain-wall sets label whole broken panes, not crack lines, so they answer two questions
only: does the model fire on real broken curtain-wall glass, and does it raise false alarms on intact
facades (reflections, mullions, sealant)? Never used to pick a checkpoint or a threshold.

    pane_recall     share of GT panes holding >= MIN_REGION_PX predicted pixels at the frozen threshold
    outside_fp100   predicted regions with < MIN_REGION_PX inside any pane, per 100 images
    intact_alarm    share of intact images (empty label file) with any predicted region
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from glass_crack_models import paths
from glass_crack_models.data.rasterize import image_paths, label_path_for, polygon_to_mask
from glass_crack_models.eval.bootstrap import cluster_bootstrap
from glass_crack_models.eval.metrics import div, sum_records
from glass_crack_models.eval.regions import extract_regions, union_mask
from glass_crack_models.protocol import MIN_REGION_PX, spread

PANE_SETS = {"curtainwall": "extras/curtainwall_test/test", "broken_pane": "extras/broken_pane/test",
             "curtainwall_tzb": "extras/curtainwall_tzb/test"}  # tiaozhanbei (plan V7); skipped until built
METRICS = ("pane_recall", "outside_fp100", "intact_alarm")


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


def load_pane_sets(limit: int | None = None) -> dict[str, list[dict]]:
    """{set: [{name, path, panes}]} for the sets present under DATA_ROOT (missing sets are skipped)."""
    out = {}
    for name, rel in PANE_SETS.items():
        root = paths.data_root() / rel
        if (root / "images").is_dir():
            out[name] = [{"name": f"{name}/{p.stem}", "path": p, "panes": read_panes(label_path_for(p))}
                         for p in spread(image_paths(root), limit)]
    return out


def pane_record(score_map: np.ndarray, panes: list[np.ndarray], thr: float) -> dict:
    h, w = score_map.shape
    regions = extract_regions(score_map, thr)
    pred = union_mask(regions, h, w)
    masks = [polygon_to_mask(p, h, w) for p in panes]
    any_pane = np.any(masks, axis=0) if masks else np.zeros((h, w), bool)
    return {"images": 1, "panes": len(masks),
            "hits": sum(int((m & pred).sum() >= MIN_REGION_PX) for m in masks),
            "outside": sum(int((r.mask & any_pane[r.y0:r.y1, r.x0:r.x1]).sum() < MIN_REGION_PX) for r in regions),
            "intact": int(not masks), "alarms": int(not masks and bool(regions))}


def stats(s: dict) -> dict:
    return {"pane_recall": div(s["hits"], s["panes"]), "outside_fp100": 100 * div(s["outside"], s["images"]),
            "intact_alarm": div(s["alarms"], s["intact"])}


def pane_summary(items: list[dict], maps: dict, thr: float, n_boot: int) -> dict:
    """Metrics for one set at the frozen threshold; 95% CI on pane recall (each image is its own cluster)."""
    recs = [pane_record(maps[it["name"]].astype(np.float32) / 255.0, it["panes"], thr) for it in items]
    if not recs:
        return {}
    total = sum_records(recs)
    out = {**stats(total), **{k: total[k] for k in ("images", "panes", "intact")}}
    _, lo, hi = cluster_bootstrap(recs, [it["name"] for it in items], lambda s: stats(s)["pane_recall"], n=n_boot)
    out["pane_recall_ci"] = [lo, hi]
    return out
