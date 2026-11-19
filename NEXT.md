# What to do next (plan V5)

Plan: `docs/model_plan_V5.md`. Drive TIDE work from **`notebooks/tide_v5.ipynb`** (branch `v5`). E7 (RF-DETR-Seg Large) is the primary model; YOLO is frozen at E1/E5; Track B gets one clDice attempt (E3c, fallback E3d) and is then frozen.

## Headline numbers (merged test, threshold-free, 3 seeds)

| Exp | Recall @ P≥0.85 | Recall @ P≥0.90 | PR area | AGDD `images/` crack recall |
|---|---|---|---|---|
| E1 | 0.825 ± 0.010 | 0.544 ± 0.114 | 0.828 ± 0.002 | 0.287 ± 0.072 |
| E5 | 0.845 ± 0.009 | 0.683 ± 0.132 | 0.837 ± 0.013 | 0.368 ± 0.174 |
| **E7** | **0.860 ± 0.012** | **0.831 ± 0.024** | **0.877 ± 0.019** | **0.598 ± 0.080** |
| E3 | 0.000 (best precision 0.58–0.68) | 0.000 | 0.422 ± 0.034 | 0.299 ± 0.459 |

**Gate for every V5 change:** mean gain > 1 SD of the reference on recall @ P≥0.85, and AGDD crack recall not lower by > 1 SD.

## 0. Laptop

1. Push branch `v5` (and merge `models` → `main` when reviewed) so TIDE can pull it.
2. If TIDE's extras lack `curtainwall_test/` and `broken_pane/` (notebook §0 says), upload the current `data/extras.zip` to `~/glass_crack/`.

## 1. TIDE, in notebook order

| § | Step | What | GPU |
|---|---|---|---|
| 0 | — | pull `v5`, setup, check extras | — |
| 1 | 0.2 | refresh tables (E7 now has 3 seeds) | — |
| 2 | 2.1 | curtain-wall pane metrics on E1/E5/E7 (`--reuse-cache`) | ~0.5 h |
| 3 | 1.1 | magnified inference on E7: `R1C`, `R2C_1024` | ~0.5 h |
| 4a–b | 1.2 | `E9pre` (CUBIT, 8k tiles) → `E9` × 3 | ~8.5 h |
| 4c | 3.1 | `E3c` × 3 (U-Net + clDice); `E3d` only if E3c fails | ~1 h each |
| 4d | 1.3 | `E10pre` → `E10` × 3, only if E9 passed | ~8 h |
| 6 | 2.2 | E8 audit: zip core → laptop sheets + verdicts → `apply_audit` → `E7_v2` re-score → `E8` × 3 | ~6.5 h |
| 7–8 | 4.x | report tables T1–T6; `predict.py` on the final checkpoint | <1 h |

`job.sh seeds <name> "0 1 2" <module> ...` runs the seeds in one background job (per-seed logs `<name>_s<seed>.log`). `job.sh` refuses to start a second GPU job while one runs (`ALLOW_PARALLEL=1` overrides).

## 2. Laptop, in parallel (critical path for E8)

Review ≥ 100 crack + 100 scratch instances from the audit sheets (notebook §6 has the commands; `scripts/label_audit_sheet.py --classes 1 3`). Put the verdicts in `docs/audit/e8_decisions.csv` (`ok`, `relabel`, `delete`, `redraw`), commit, push.

## 3. Rules of thumb

- One GPU job at a time; rerun the same command to resume.
- AGDD and the curtain-wall pane sets are external: never used for checkpoint or threshold selection. NCUGD stays out.
- After the audit, everything on audited labels runs with `GLASS_LABELS=v2`; those rows are recorded as `<exp>_v2`, so they never mix with v1 rows.
- RF-DETR keeps `last.ckpt` every epoch and one 570 MB archive at the end (`checkpoint_interval`).
