# What to do next (plan v4)

Status: Phase 1 done. NCUGD dropped. **M1, E4 (3 seeds), E4b (3 seeds), E5pre, E6pre** trained/scored on TIDE. Track C (RF-DETR) scaffold is on branch `models`. Drive work from `notebooks/tide_v4.ipynb`.

Do **not** block on labeling the ~400 undecided rows in `outputs/review/gdd2_train.csv`. That review is Phase 2 quality work. E8 only needs a later **100 crack + 100 scratch** crop audit, not clearing that queue.

---

## Headline numbers (threshold-free, merged test)

| Exp | Seeds | Recall @ P≥0.85 | vs E1 gate |
|---|---|---|---|
| **E1** | 3 | **0.825 ± 0.010** | baseline |
| R2_1024 (M1) | 1 | **0.847** | resolution win on glass |
| E4 | 3 | 0.549 ± 0.278 | **fail** |
| E4b | 3 | 0.259 ± 0.075 | **fail** (lower FP/100) |
| E3 | 2 (s0,s2) | 0.000 @ P≥0.85* | architecture; AGDD strong |

\*U-Net scores are soft — frozen-thr / AGDD still informative. **E3_s1** has weights but no eval folder yet.

---

## 0. Laptop (before / while opening TIDE)

1. Push branch `models` when ready so TIDE can `git checkout models && git pull`.
2. Confirm `data/extras.zip` exists (~2.8 GB) — already used for E4b/E5/E6.
3. Primary references: `notebooks/tide_v4.ipynb`, `README.md` §9, `docs/model_plan_V4.md`, Track C plan `docs/superpowers/plans/2026-11-16-rfdetr-track-c.md`.

---

## 1. TIDE session

Spawn: **PyTorch Notebook**, 1× L40, 8 CPU, 32 GB RAM.  
Open `notebooks/tide_v4.ipynb` under `~/glass_crack/cracked/`.

### Step A — Pull + setup
Checkout **`models`**, run setup (~2 GB). Venv gets **torch 2.5.1+cu121** + **transformers 5.14.1** + `rfdetr[train]==1.12.1` (5.19 needs torch≥2.6). Confirm `Track C imports OK`.

### Step B — Finish E3_s1 eval (quick)
```bash
"$PY" -m glass_crack_models.eval.run_eval \
  --checkpoint "$OUT_ROOT/runs/E3_s1/best.pth" --exp-id E3 --seed 1 \
  --device cuda --task unet-resnet34 --compute-units "TIDE $GPU_NAME"
```

### Step C — Track C: RF-DETR-Seg Large (architecture compare)
Requires `rfdetr[train]` in the TIDE venv. Launch with `train_rfdetr` (not `train_yolo`):

```bash
# 1-epoch smoke first (writes E7_s0_smoke)
bash "$CODE_DIR/scripts/tide/job.sh" start E7_s0_smoke glass_crack_models.train.train_rfdetr \
  --config e7_rfdetr_seg.yaml --seed 0 --smoke --device cuda --workers "$WORKERS" \
  --compute-units "TIDE $GPU_NAME"

# Full run
CFG=e7_rfdetr_seg.yaml; NAME=E7; SEED=0
MODULE=glass_crack_models.train.train_rfdetr
bash "$CODE_DIR/scripts/tide/job.sh" start ${NAME}_s$SEED $MODULE \
  --config $CFG --seed $SEED --device cuda --workers "$WORKERS" \
  --compute-units "TIDE $GPU_NAME"
```

Compare when seeds exist:
```bash
"$PY" -m glass_crack_models.eval.compare_runs \
  --runs E1_s0 E1_s1 E1_s2 E3_s0 E3_s1 E3_s2 E7_s0 \
  --out "$OUT_ROOT/results/yolo_unet_rfdetr"
```

### Step D — M4 fine-tunes (optional; E4/E4b already failed YOLO stack gate)
`E5pre_s0` and `E6pre_s0` weights exist. Fine-tune glass:
1. `E5` from `e5_yolo_cubit_ft.yaml` (seeds 0–2) using E5pre checkpoint.
2. `E6` (CarDD) **only if E5 helps**.

### Step E — Compare
Notebook §7 regenerates full `compare_runs`, architecture trio, and YOLO stack tables.

---

## 2. Parallel (laptop, optional, not a gate)

| Task | When |
|---|---|
| 100 crack + 100 scratch crop audit → E8 | Before claiming label quality fixed |
| Finish `gdd2_train` review (~400 empty decisions) | Phase 2; never blocks TIDE |
| Curtain-wall micro test / V1 AGDD dual-view filter | After M-series / Track C |

---

## 3. Rules of thumb

- One GPU job at a time; resume by re-running the same `job.sh start …` command.
- Keep the browser/session alive or accept that the **server** dies after 12 h with no connection (background jobs do not survive a full stop).
- Do not train on AGDD (held-out). Do not bring NCUGD back.
- Gate each **YOLO recipe** on beating E1 threshold-free before stacking the next change. Architecture tracks (E3/E7) are compare-only.
- RF-DETR checkpoint preference: `checkpoint_best_total.pth` → ema → regular.

Primary references: `notebooks/tide_v4.ipynb`, `README.md` §9, `docs/model_plan_V4.md`.
