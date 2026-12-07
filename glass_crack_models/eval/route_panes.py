"""Crack-specialist routing on cached score maps (plan V7 S5, 2026-12-07). CPU only, no new predictions.

The base model (E15) keeps everything it finds: cracks, scratches and `broken_glass` (shattered panes).
A crack specialist that has no `broken_glass` class (E7: RF-DETR; E12p: #6's Mask R-CNN) only *adds* regions,
and only where the base also responds:

    a specialist region (connected component at the specialist's own frozen threshold) is kept
    when the base's raw score somewhere inside it reaches the gate g.

    g = 0               every specialist region is kept (plain union of the two models)
    g = base threshold  only regions the base already finds at its operating point (adds pixels, not panes)

The combined map keeps the base's own scores and lifts kept specialist pixels to at least the base threshold; it is
scored at the base threshold with the usual pane and merged-test code, so with no specialist it reproduces the
base's own rows exactly.

Seeds are paired (E15_s0 with E7_s0, ...). Pane sets are external: the gate grid is fixed in advance
(plan V7 S5 pre-registers g = 0.05 as the primary setting); never pick g from these tables.

    python -m glass_crack_models.eval.route_panes --base E15 --spec E7 E12p --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from glass_crack_models import paths
from glass_crack_models.eval import metrics as M
from glass_crack_models.eval import panes as pane_eval
from glass_crack_models.eval.regions import extract_regions

GATES = (0.0, 0.01, 0.05, 0.2)
PRIMARY_GATE = 0.05
PANE_SETS = ("curtainwall_tzb_v2", "curtainwall_v2", "facade_intact")
# (column key, label, digits)
COLUMNS = [("tzb_v2:pane_recall_inscope", "tzb_v2 in-scope", 3), ("tzb_v2:pane_recall_crack", "tzb_v2 crack", 3),
           ("tzb_v2:pane_recall_partial", "tzb_v2 partial", 3), ("tzb_v2:pane_recall_shattered", "tzb_v2 shattered", 3),
           ("tzb_v2:outside_fp100", "tzb_v2 FP/100", 1), ("cw_v2:pane_recall", "cw_v2 recall", 3),
           ("cw_v2:outside_fp100", "cw_v2 FP/100", 1), ("facade:outside_fp100", "facade FP/100", 1),
           ("facade:intact_alarm", "facade alarm", 3), ("test:f1", "test region F1", 3), ("test:px_f1", "test pixel F1", 3),
           ("test:px_precision", "test pixel P", 3), ("test:px_recall", "test pixel R", 3)]
SHORT = {"curtainwall_tzb_v2": "tzb_v2", "curtainwall_v2": "cw_v2", "facade_intact": "facade", "test": "test"}


def gated_specialist(spec: np.ndarray, spec_thr: float, base: np.ndarray, gate: float) -> np.ndarray:
    """Bool mask of the specialist's regions (at spec_thr) inside which the base score reaches `gate`."""
    keep = np.zeros(spec.shape, bool)
    for r in extract_regions(spec, spec_thr):
        if gate <= 0 or base[r.y0:r.y1, r.x0:r.x1][r.mask].max() >= gate:
            keep[r.y0:r.y1, r.x0:r.x1] |= r.mask
    return keep


def route(base_u8: np.ndarray, base_thr: float, spec_u8: np.ndarray | None, spec_thr: float, gate: float) -> np.ndarray:
    """Score map to read at `base_thr`: the base's own scores, raised inside kept specialist regions to the
    specialist's score rescaled to the base's threshold (never below it). Base pixels are never lowered, so
    with no specialist this is exactly the base map (region matching, which orders by score, is unchanged)."""
    base = base_u8.astype(np.float32) / 255.0
    if spec_u8 is None:
        return base
    spec = spec_u8.astype(np.float32) / 255.0
    keep = gated_specialist(spec, spec_thr, base, gate)
    lifted = np.clip(np.maximum(spec * (base_thr / spec_thr), base_thr), 0.0, 1.0)
    return np.where(keep, np.maximum(base, lifted), base)


def run_threshold(run_dir: Path) -> float:
    s = json.loads((run_dir / "summary.json").read_text())
    return float(s.get("operating_point", {}).get("threshold", s["meta"]["threshold"]))


def load_cache(run_dir: Path, name: str) -> dict[str, np.ndarray] | None:
    f = run_dir / "cache" / f"{name}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def score_combo(base_dir: Path, spec_dir: Path | None, gate: float, pane_items: dict, test_items: list | None) -> dict:
    """{'<set>:<metric>': value} for one base/specialist pair at one gate."""
    bthr = run_threshold(base_dir)
    sthr = run_threshold(spec_dir) if spec_dir else 0.5
    out = {}
    for name, items in pane_items.items():
        bmaps = load_cache(base_dir, f"panes_{name}")
        smaps = load_cache(spec_dir, f"panes_{name}") if spec_dir else None
        if bmaps is None or (spec_dir and smaps is None):
            continue
        recs = [pane_eval.pane_record(route(bmaps[it["name"]], bthr, smaps[it["name"]] if smaps else None, sthr, gate),
                                      it["panes"], bthr, it.get("kinds"))
                for it in items]
        s = _pane_stats(recs)
        out.update({f"{SHORT[name]}:{k}": v for k, v in s.items()})
    if test_items:
        bmaps, smaps = load_cache(base_dir, "test"), (load_cache(spec_dir, "test") if spec_dir else None)
        if bmaps is not None and (not spec_dir or smaps is not None):
            recs = [M.image_record(route(bmaps[it["name"]], bthr, smaps[it["name"]] if smaps else None, sthr, gate),
                                   it["gts"], bthr, it["slice"], cldice=False, crack_label=1)
                    for it in test_items]
            s = M.summarize(recs)
            out.update({f"test:{k}": s[k] for k in ("f1", "recall", "precision", "px_f1", "px_precision", "px_recall")})
    return out


def _pane_stats(recs: list[dict]) -> dict:
    """pane_summary's point estimates (no bootstrap) from ready pane records."""
    total = M.sum_records(recs)
    out = pane_eval.stats(total)
    for key in (k for k in total if k.startswith("panes:")):
        kind = key.split(":", 1)[1]
        out[f"pane_recall_{kind}"] = M.div(total[f"hits:{kind}"], total[key])
    if n := sum(total.get(f"panes:{k}", 0) for k in pane_eval.IN_SCOPE):
        out["pane_recall_inscope"] = M.div(sum(total.get(f"hits:{k}", 0) for k in pane_eval.IN_SCOPE), n)
    return out


def mean_sd(values: list[float]) -> tuple[float, float, int]:
    v = [x for x in values if x == x]
    if not v:
        return math.nan, math.nan, 0
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0), len(v)


def markdown(rows: dict[str, list[dict]]) -> str:
    head = "| Setting | " + " | ".join(c[1] for c in COLUMNS) + " |"
    lines = [head, "|---|" + "---|" * len(COLUMNS)]
    for label, per_seed in rows.items():
        cells = []
        for key, _, d in COLUMNS:
            m, sd, n = mean_sd([r.get(key, math.nan) for r in per_seed])
            cells.append("-" if n == 0 else f"{m:.{d}f}" + (f" ± {sd:.{d}f}" if n > 1 else ""))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="E15")
    ap.add_argument("--spec", nargs="+", default=["E7", "E12p"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--gates", nargs="+", type=float, default=list(GATES))
    ap.add_argument("--no-test", action="store_true", help="skip merged test (pane sets only)")
    ap.add_argument("--out", type=Path, default=None, help="markdown output (default: results/v7_route.md)")
    args = ap.parse_args(argv)

    evals = paths.out_root() / "evals"
    pane_items = {k: v for k, v in pane_eval.load_pane_sets().items() if k in PANE_SETS}
    test_items = None
    if not args.no_test:
        from glass_crack_models.eval.run_eval import load_seg_split, manifest_groups  # heavy imports only when needed
        merged = paths.merged_dir()
        test_items = load_seg_split(merged / "test", manifest_groups(merged))

    rows: dict[str, list[dict]] = {}
    base_dirs = {s: evals / f"{args.base}_s{s}" for s in args.seeds}
    rows[f"{args.base} alone"] = [score_combo(base_dirs[s], None, 0.0, pane_items, test_items) for s in args.seeds]
    print(f"{args.base} alone done", flush=True)
    for spec in args.spec:
        for gate in args.gates:
            label = f"{args.base} + {spec}, g = {gate:g}" + (" (primary)" if gate == PRIMARY_GATE else "")
            rows[label] = [score_combo(base_dirs[s], evals / f"{spec}_s{s}", gate, pane_items, test_items)
                           for s in args.seeds]
            print(f"{label} done", flush=True)

    md = (f"## Crack-specialist routing (plan V7 S5): {args.base} + gated specialist, seeds {args.seeds}\n\n"
          "g = minimum base score inside a specialist region for it to be kept (0 = plain union). "
          f"Pre-registered primary: g = {PRIMARY_GATE:g}.\n\n" + markdown(rows) + "\n")
    out = args.out or paths.results_csv().parent / "v7_route.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    (out.with_suffix(".json")).write_text(json.dumps(rows, indent=1, default=float))
    print(md)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
