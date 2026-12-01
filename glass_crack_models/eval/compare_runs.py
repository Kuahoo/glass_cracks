"""Threshold-free comparison of finished runs (Phase 1), from the sweeps already stored in summary.json.

    python -m glass_crack_models.eval.compare_runs                     # every run under OUT_ROOT/evals
    python -m glass_crack_models.eval.compare_runs --runs E1_s0 E1_s1 E1_s2 E2_s0 E2_s1 E2_s2 E3_s0

No GPU and no data needed. Per run, from the threshold sweeps (0.05 .. 0.95):
- test recall at a fixed precision (max recall over thresholds whose precision reaches the target),
  the FP/100 at that threshold, area under the precision/recall curve (AP, step-interpolated over the
  grid, so it covers recalls the grid reaches and is comparable across runs only), and the best test F1
  (an oracle number: never used to pick anything);
- AGDD per view at the frozen threshold (recall, crack recall, precision) and AP per view; the pair
  recall is left out on purpose (report the views separately);
- curtain-wall pane sets at the frozen threshold (pane recall, outside FP/100, intact alarm; plan V5);
Then mean +/- SD over seeds per experiment. Writes <out>/compare_runs.csv (per run) and
<out>/compare_runs.md (tables), default out = OUT_ROOT/results.

--gate <exp_id> adds the adoption verdict of every other experiment against that reference (plan V7 §2):
curtainwall_tzb_v2 in-scope pane recall (crack + shattered + partial: cracked glass in the frame, the
commercial-skyscraper case; plan V7 S1″) must rise by more than the reference's SD, while merged recall @ P>=0.85
may not fall, and outside FP/100 on either audited curtain-wall set and on facade_intact may not rise, by more than
the reference's SD. Shown, not gated: tzb_v2 crack and partial recall (E13's weak types), curtainwall_v2 pane
recall (mostly holes, rare on skyscrapers), AGDD crack recall (aircraft glass under a microscope), intact alarms.
A run missing a gated metric is "incomplete" (re-score it on the v2 sets, notebook §1b).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from glass_crack_models import paths
from glass_crack_models.eval.metrics import PX_STATS, WIDTH_STATS
from glass_crack_models.eval.panes import METRICS as PANE_METRICS, PANE_SETS
from glass_crack_models.protocol import AGDD_VIEWS

SPLIT_SWEEPS = {"valid": "merged valid", "test": "merged test"}

# Adoption gate (plan V7 §2): (key, label, +1 if higher is better, digits)
# The target is cracked glass still in the frame on commercial curtain walls: curtainwall_tzb_v2 in-scope recall
# (the audited tzb set, S1″; holes are left out of the target). curtainwall_v2 is mostly holes (glass missing), rare
# on skyscrapers, so its recall is shown, not gated; its false alarms still are.
# facade_intact (plan V7 S3) is intact glass façades only: its false-alarm count per 100 photos is guarded, and
# its intact alarm (share of photos with any alarm) is shown.
GATE_TARGETS = (("panes_curtainwall_tzb_v2_pane_recall_inscope", "tzb_v2 in-scope recall", 1, 3),)
GATE_GUARDS = (("test_recall@p0.85", "merged R@P≥0.85", 1, 3),
               ("panes_curtainwall_v2_outside_fp100", "curtainwall_v2 outside FP/100", -1, 1),
               ("panes_curtainwall_tzb_v2_outside_fp100", "tzb_v2 outside FP/100", -1, 1),
               ("panes_facade_intact_outside_fp100", "facade_intact FP/100", -1, 1))
GATE_SHOWN = (("panes_curtainwall_tzb_v2_pane_recall_crack", "tzb_v2 crack recall", 1, 3),
              ("panes_curtainwall_tzb_v2_pane_recall_partial", "tzb_v2 partial recall", 1, 3),
              ("panes_curtainwall_v2_pane_recall", "curtainwall_v2 pane recall", 1, 3),
              ("agdd_images_crack_recall@op", "AGDD `images/` crack recall", 1, 3),
              ("panes_curtainwall_v2_intact_alarm", "curtainwall_v2 intact alarm", -1, 3),
              ("panes_facade_intact_intact_alarm", "facade_intact intact alarm", -1, 3))


def _ok(x) -> bool:
    return isinstance(x, (int, float)) and not math.isnan(x)


def recall_at_precision(rows: list[dict], target: float, rkey: str = "recall", pkey: str = "precision") -> dict:
    """Highest recall among sweep rows with precision >= target; recall 0 if no threshold gets there."""
    ok = [r for r in rows if _ok(r.get(pkey)) and _ok(r.get(rkey)) and r[pkey] >= target]
    if not ok:
        return {"recall": 0.0, "thr": None, "fp100": float("nan")}
    best = max(ok, key=lambda r: (r[rkey], r["thr"]))
    return {"recall": best[rkey], "thr": best["thr"], "fp100": best.get("fp100", float("nan"))}


def pr_auc(rows: list[dict], rkey: str = "recall", pkey: str = "precision") -> float:
    """Step-interpolated area under the PR points (precision at r = best precision at recall >= r)."""
    pts = sorted((r[rkey], r[pkey]) for r in rows if _ok(r.get(rkey)) and _ok(r.get(pkey)))
    if not pts:
        return 0.0
    area, prev_r = 0.0, 0.0
    for i, (rec, _) in enumerate(pts):
        p_env = max(p for _, p in pts[i:])
        area += (rec - prev_r) * p_env
        prev_r = rec
    return area


def best_f1(rows: list[dict]) -> float:
    vals = [r["f1"] for r in rows if _ok(r.get("f1"))]
    return max(vals) if vals else 0.0


def run_metrics(summary: dict, precisions: list[float]) -> dict:
    meta, sweeps = summary["meta"], summary.get("sweeps", {})
    out = {"run": f"{meta['exp_id']}_s{meta['seed']}", "exp_id": meta["exp_id"], "seed": meta["seed"],
           "threshold": meta.get("threshold")}
    test = summary.get("test", {})
    for k in ("recall", "precision", "fp100", "mask_iou", "cldice", "f1", "strict_precision", "strict_recall", *PX_STATS, *WIDTH_STATS):
        out[f"test_{k}@op"] = test.get(k, float("nan"))
    for split, key in SPLIT_SWEEPS.items():
        rows = sweeps.get(key)
        if not rows:
            continue
        out[f"{split}_ap"] = pr_auc(rows)
        if split == "test":
            out["test_best_f1"] = best_f1(rows)
            for p in precisions:
                r = recall_at_precision(rows, p)
                out[f"test_recall@p{p:.2f}"] = r["recall"]
                out[f"test_fp100@p{p:.2f}"] = r["fp100"]
                out[f"test_thr@p{p:.2f}"] = r["thr"] if r["thr"] is not None else float("nan")
    agdd = summary.get("agdd", {})
    for v in AGDD_VIEWS:
        s = agdd.get(v)
        if s:
            out[f"agdd_{v}_recall@op"] = s.get("recall", float("nan"))
            out[f"agdd_{v}_crack_recall@op"] = s.get("crack_recall", float("nan"))
            out[f"agdd_{v}_precision@op"] = s.get("precision", float("nan"))
        rows = sweeps.get(f"AGDD {v}/ (box)")
        if rows:
            out[f"agdd_{v}_ap"] = pr_auc(rows, f"{v}_recall", f"{v}_precision")
    for name, s in summary.get("panes", {}).items():
        for k in PANE_METRICS:
            out[f"panes_{name}_{k}"] = s.get(k, float("nan"))
        for k, v in s.items():  # per damage type (curtainwall_v2)
            if k.startswith("pane_recall_") and k != "pane_recall_ci":
                out[f"panes_{name}_{k}"] = v
    return out


def load_runs(eval_root: Path, names: list[str] | None) -> list[dict]:
    dirs = [eval_root / n for n in names] if names else sorted(p for p in eval_root.iterdir() if p.is_dir())
    out = []
    for d in dirs:
        f = d / "summary.json"
        if not f.exists():
            if names:
                print(f"skip {d.name}: no summary.json")
            continue
        s = json.loads(f.read_text())
        if s.get("meta", {}).get("limit") or d.name.endswith("_smoke"):
            continue
        out.append(s)
    return out


def mean_sd(vals: list[float]) -> tuple[float, float, int]:
    v = [x for x in vals if _ok(x)]
    if not v:
        return float("nan"), float("nan"), 0
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")
    return m, sd, len(v)


def aggregate(per_run: list[dict]) -> dict[str, dict[str, tuple[float, float, int]]]:
    by_exp: dict[str, list[dict]] = {}
    for r in per_run:
        by_exp.setdefault(r["exp_id"], []).append(r)
    cols = list(dict.fromkeys(k for r in per_run for k in r if k not in ("run", "exp_id", "seed")))
    return {e: {c: mean_sd([r.get(c, float("nan")) for r in rs]) for c in cols} for e, rs in sorted(by_exp.items())}


def _cell(stat: tuple[float, float, int], digits: int) -> str:
    m, sd, n = stat
    if n == 0:
        return "-"
    return f"{m:.{digits}f}" + (f" ± {sd:.{digits}f}" if n > 1 else "")


def markdown(agg: dict, precisions: list[float]) -> str:
    p0 = precisions[len(precisions) // 2] if precisions else 0.85
    test_cols = [(f"test_recall@p{p:.2f}", f"Recall @ P≥{p:.2f}", 3) for p in precisions]
    test_cols += [(f"test_fp100@p{p0:.2f}", f"FP/100 @ P≥{p0:.2f}", 1), ("test_ap", "PR area", 3),
                  ("test_best_f1", "Best F1 (oracle)", 3), ("valid_ap", "Valid PR area", 3),
                  ("test_recall@op", "Recall @ frozen thr", 3), ("test_cldice@op", "clDice @ frozen thr", 3),
                  ("threshold", "Frozen thr", 2)]
    agdd_cols = []
    for v in AGDD_VIEWS:
        agdd_cols += [(f"agdd_{v}_recall@op", f"`{v}/` recall", 3), (f"agdd_{v}_crack_recall@op", f"`{v}/` crack recall", 3),
                      (f"agdd_{v}_ap", f"`{v}/` PR area", 3)]
    pane_cols = []
    for name in PANE_SETS:
        pane_cols += [(f"panes_{name}_pane_recall", f"{name} pane recall", 3),
                      (f"panes_{name}_outside_fp100", f"{name} outside FP/100", 1),
                      (f"panes_{name}_intact_alarm", f"{name} intact alarm", 3)]

    paper_cols = [("test_precision@op", "Region P", 3), ("test_recall@op", "Region R", 3), ("test_f1@op", "Region F1", 3),
                  ("test_strict_precision@op", "Strict P", 3), ("test_strict_recall@op", "Strict R", 3),
                  ("test_px_precision@op", "Pixel P", 3), ("test_px_recall@op", "Pixel R", 3), ("test_px_f1@op", "Pixel F1", 3),
                  ("test_mask_iou@op", "Defect IoU", 3), ("test_px_miou@op", "mIoU (defect + bg)", 3),
                  ("test_px_accuracy@op", "Pixel accuracy", 4),
                  ("test_px_precision_tol@op", "Pixel P ±3 px", 3), ("test_px_recall_tol@op", "Pixel R ±3 px", 3),
                  ("test_pred_width@op", "Pred width px", 2), ("test_gt_width@op", "GT width px", 2)]

    kind_cols = [(k, k.removeprefix("panes_").replace("_pane_recall_", " ") + " recall", 3)
                 for k in dict.fromkeys(k for a in agg.values() for k in a) if "_pane_recall_" in k]
    missing = (float("nan"), float("nan"), 0)

    def table(cols):
        head = "| Experiment | Seeds | " + " | ".join(c[1] for c in cols) + " |"
        sep = "|---|---|" + "---|" * len(cols)
        body = [f"| {e} | {max(st[2] for st in a.values())} | " + " | ".join(_cell(a.get(k, missing), d) for k, _, d in cols) + " |"
                for e, a in agg.items()]
        return "\n".join([head, sep, *body])

    return ("## Merged test, threshold-free (mean ± SD over seeds)\n\n" + table(test_cols) +
            "\n\n## External sets at the frozen threshold (AGDD per view; pair recall not reported)\n\n" + table(agdd_cols) +
            "\n\n## Curtain-wall panes at the frozen threshold (plan V5; external, never used for selection)\n\n" +
            table(pane_cols) +
            (("\n\n## Pane recall by damage type (audited sets)\n\n" + table(kind_cols)) if kind_cols else "") +
            "\n\n## Paper-style metrics on merged test at the frozen threshold (compare with literature #6)\n\n" +
            table(paper_cols) + "\n")


def gate(agg: dict, ref: str) -> str:
    """Markdown verdicts of every experiment against `ref` under the plan V7 §2 rule: a target rises by more than
    the reference's SD and none falls by more; no guard worsens by more."""
    if ref not in agg:
        raise SystemExit(f"--gate {ref}: not among the compared experiments {sorted(agg)}")
    r = agg[ref]

    def delta(a, key, sign):
        """(signed improvement, reference SD, raw difference), or None when either side lacks the metric."""
        (m, _, n), (rm, rsd, rn) = a.get(key, (math.nan, 0, 0)), r.get(key, (math.nan, 0, 0))
        return (sign * (m - rm), rsd, m - rm) if n and rn and _ok(rsd) and _ok(m) and _ok(rm) else None

    def cell(d, digits, mark=None):
        return "-" if d is None else f"{d[2]:+.{digits}f} (SD {d[1]:.{digits}f})" + ("" if mark is None else " " + mark)

    head = [*GATE_TARGETS, *GATE_GUARDS, *GATE_SHOWN]
    lines = ["| Experiment | " + " | ".join(f"Δ {c[1]}" for c in head) + " | Verdict |",
             "|---|" + "---|" * (len(head) + 1)]
    for e, a in agg.items():
        if e == ref:
            continue
        cells, complete = [], True
        ups, downs = [], []
        for key, _, sign, digits in GATE_TARGETS:
            d = delta(a, key, sign)
            complete &= d is not None
            up, down = d is not None and d[0] > d[1], d is not None and d[0] < -d[1]
            ups.append(up)
            downs.append(down)
            cells.append(cell(d, digits, "✓" if up else "✗" if down else "·"))
        guards = []
        for key, _, sign, digits in GATE_GUARDS:
            d = delta(a, key, sign)
            complete &= d is not None
            guards.append(d is not None and d[0] >= -d[1])
            cells.append(cell(d, digits, "✓" if guards[-1] else "✗"))
        cells += [cell(delta(a, key, sign), digits) for key, _, sign, digits in GATE_SHOWN]
        verdict = ("incomplete" if not complete else
                   "**adopt**" if any(ups) and not any(downs) and all(guards) else "reject")
        lines.append(f"| {e} | " + " | ".join(cells) + f" | {verdict} |")
    return (f"\n## Adoption gate vs {ref} (plan V7 §2: tzb_v2 in-scope recall up > 1 SD (✓ up, · within 1 SD, "
            "✗ down); merged R@P≥0.85 and the three FP/100 guards not worse by > 1 SD; last six columns shown, "
            "not gated)\n\n" + "\n".join(lines) + "\n")


def write_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=header)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) and _ok(v) else ("" if isinstance(v, float) else v))
                         for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="Run folder names under OUT_ROOT/evals (default: all, smoke runs skipped)")
    ap.add_argument("--evals", type=Path, default=None, help="Default OUT_ROOT/evals")
    ap.add_argument("--precisions", type=float, nargs="+", default=[0.80, 0.85, 0.90])
    ap.add_argument("--out", type=Path, default=None, help="Default OUT_ROOT/results")
    ap.add_argument("--gate", default=None, help="Reference exp_id: add the plan V7 §2 adoption verdicts against it")
    args = ap.parse_args(argv)

    summaries = load_runs(args.evals or paths.out_root() / "evals", args.runs)
    if not summaries:
        raise SystemExit("no finished runs found (looked for evals/<run>/summary.json)")
    per_run = [run_metrics(s, args.precisions) for s in summaries]
    agg = aggregate(per_run)
    out = args.out or paths.out_root() / "results"
    write_csv(per_run, out / "compare_runs.csv")
    md = markdown(agg, args.precisions) + (gate(agg, args.gate) if args.gate else "")
    (out / "compare_runs.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"runs: {', '.join(r['run'] for r in per_run)}")
    print(f"wrote {out / 'compare_runs.csv'} and {out / 'compare_runs.md'}")


if __name__ == "__main__":
    main()
