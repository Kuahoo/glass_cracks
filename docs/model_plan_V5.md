# Glass Crack Segmentation — Model Plan V5

**Date:** 2026-11-19 · **Branch:** `models` · **Compute:** SDSU TIDE, 1× L40, 8 CPU, 32 GB RAM, 12 h sessions
**Supersedes:** `docs/model_plan_V4.md`. V4 rules stay in force unless this plan changes them.
**Companions:** `docs/literature.md` (paper numbers `#n` below), `docs/superpowers/plans/2026-11-19-literature-methods.md` (method selection; V5 Workstreams 1 and 3 implement it).

**Rules:** DRY, KISS, YAGNI. Reuse existing config keys, CLI flags and helpers before adding new ones. Every change is gated; nothing stacks until it passes its gate.

---

## 1. Summary

V4 asked whether resolution, augmentation, hard negatives or proxy pre-training could lift the YOLO baseline. The answer: proxy pre-training a little (E5), the rest no. The architecture change did far more: **RF-DETR-Seg Large (E7) is now the best model on every metric.**

V5 makes E7 the primary model and does five things:

1. **Close out V4** — commit, review and merge `models`; refresh the stale tables.
2. **Improve E7** — magnified inference (no code), then CUBIT pre-training for RF-DETR (E9).
3. **Test on real curtain-wall glass** — a pane-level external test on the curtain-wall sets already on disk, and the crack/scratch label audit (E8).
4. **Fix or freeze Track B** — one clDice attempt (E3c) so the academic comparison has a valid U-Net row.
5. **Ship** — `predict.py` on the final E7 checkpoint, plus final tables for the report.

---

## 2. Where V4 ended

Merged test set, threshold-free, mean ± SD over 3 seeds (`compare_runs`, refreshed 2026-11-19):

| Exp | Model | R@P≥0.85 | R@P≥0.90 | PR area | FP/100 @P≥0.85 | AGDD `images/` crack recall |
|---|---|---|---|---|---|---|
| E1 | YOLO26s-seg, 4-class | 0.825 ± 0.010 | 0.544 ± 0.114 | 0.828 ± 0.002 | 29.1 | 0.287 ± 0.072 |
| E5 | E1 + CUBIT pre-train | 0.845 ± 0.009 | 0.683 ± 0.132 | 0.837 ± 0.013 | 29.3 | 0.368 ± 0.174 |
| **E7** | **RF-DETR-Seg Large** | **0.860 ± 0.012** | **0.831 ± 0.024** | **0.877 ± 0.019** | **26.8** | **0.598 ± 0.080** |
| E3 | U-Net ResNet34 | 0.000 | 0.000 | 0.422 ± 0.034 | — | 0.299 ± 0.459 |
| E4 | E1 + blur/JPEG aug | 0.549 ± 0.278 | 0.377 ± 0.151 | 0.788 ± 0.038 | 17.1 | 0.310 ± 0.158 |
| E4b | E4 + 30% hard neg | 0.259 ± 0.075 | 0.215 ± 0.003 | 0.765 ± 0.014 | 4.3 | 0.276 ± 0.158 |

M1 (E1_s0 weights, inference only): `R1` (2× magnified tiles) R@P≥0.90 0.715 vs 0.441; `R2_1024` (1024 whole) PR area 0.862 vs 0.830.

### V4 milestone verdicts

| V4 item | Result | V5 action |
|---|---|---|
| M0 baseline | Done | — |
| M1 resolution | Magnification helps YOLO at high precision | Repeat on E7 (1.1) |
| M2 E4 augmentation | Failed: −4 pts PR area | Retire recipe |
| M3 E4b hard negatives | Failed: recall 0.26 | Retire; revisit only if 2.1 shows facade false alarms (§8) |
| M3 E8 label audit | Not done | Do (2.2), on the E7 recipe |
| M4 E5 CUBIT | Passed, small gain | Port to RF-DETR as E9 (1.2) |
| M4 E6 CarDD | Pre-train done (`E6pre_s0`), fine-tune not run | Drop for YOLO. CarDD for RF-DETR only if E9 passes (1.3) |
| V1 AGDD dual-view filter | Not done | Drop: AGDD's two lighting views are a lab rig, not a UAV feature |
| Curtain-wall micro test (V4 §5) | Not built by hand; Roboflow sets now cover it at pane level | Build the evaluation (2.1) |
| Track C (E7) | Done, best model | Primary model |

### E3 diagnosis (corrects earlier notes)

E3's best test precision at *any* threshold is 0.58–0.68, with 56–104 false-positive regions per 100 images. No threshold reaches P≥0.80, and a monotonic recalibration cannot change a PR curve. The masks are the problem, not the threshold.

---

## 3. Decisions

| Topic | V5 decision | Why |
|---|---|---|
| Primary model | E7 recipe (RF-DETR-Seg Large, COCO init, balanced weighting) | Best on every metric, 3 seeds |
| Track A | Frozen at E1 and E5 as fast baselines; no new YOLO recipes | E4 and E4b failed; E7 beats E5 |
| Track B | One fix attempt (E3c), one fallback (E3d), then frozen | Needed only for the cross-architecture comparison |
| Headline metric | Recall @ P≥0.85, merged test, mean ± SD over 3 seeds | Unchanged |
| Adoption gate | Mean gain > 1 SD of the reference **and** no AGDD crack-recall drop > 1 SD | Unchanged in spirit; written out once here and reused below |
| External tests | AGDD (both views) + **new** curtain-wall pane-level test | Never used for checkpoint or threshold selection |
| Excluded | NCUGD, AGDD for training, V1 filter, items in §9 | — |
| Seeds | 3 for anything compared; 1 for pre-training stages and smoke runs | Unchanged |

---

## 4. Workstreams

Each step lists: why, code, config, tests, commands, gate. Code changes land in **one PR** (Workstream 0.5) before the first TIDE session, so TIDE time goes to runs only.

### Workstream 0 — Close out V4 (laptop)

**0.1 Commit pending work.** Working tree has `.gitignore`, `NEXT.md`, `docs/literature.md` and the literature-methods plan uncommitted. Commit them. Refresh `Claud_Context.md`: it still says Task 4 is not started, but `d419854` documented Track C and the branch is pushed.

**0.2 Refresh tables.** `outputs/results/compare_runs.md` predates E7_s2.

```bash
"$PY" -m glass_crack_models.eval.compare_runs
"$PY" -m glass_crack_models.eval.compare_runs --runs E1_s0 E1_s1 E1_s2 E3_s0 E3_s1 E3_s2 E7_s0 E7_s1 E7_s2 \
  --out "$OUT_ROOT/results/yolo_unet_rfdetr"
```

**0.3 DRY fix.** `train/train_rfdetr.py` defines its own `spread()`; `protocol.py` already has one with the same behaviour. Import it and delete the copy. Existing tests cover it.

**0.4 Branch review and merge.** Review `models` against `main` (15 commits), then open a PR when you approve it. V5 work branches from the merged `main` as `v5`.

**0.5 V5 code PR.** Steps 1.2, 2.1, 2.2 and 3.1 each add a small amount of code. Implement them together on `v5`, run all unit tests on the laptop, and run the RF-DETR `--smoke` once on TIDE before any full run.

**Gate:** tests pass; `models` merged; E7 row shows 3 seeds.

### Workstream 1 — Improve E7

#### 1.1 Magnified inference on E7 (no code) · #55 SAHI, #20

`run_eval --imgsz N` upsamples the image to N px on its long side before 640 px tiling. RF-DETR resizes each tile internally, so the YOLO gain may not carry over.

```bash
for S in 0 1 2; do
  CK="$OUT_ROOT/runs/E7_s$S/checkpoint_best_total.pth"
  "$PY" -m glass_crack_models.eval.run_eval --checkpoint "$CK" --exp-id R1C      --seed $S --imgsz 1280        --device cuda --notes "E7, 1280 tiled"
  "$PY" -m glass_crack_models.eval.run_eval --checkpoint "$CK" --exp-id R2C_1024 --seed $S --imgsz 1024 --whole --device cuda --notes "E7, 1024 whole"
done
"$PY" -m glass_crack_models.eval.compare_runs --runs E7_s0 E7_s1 E7_s2 R1C_s0 R1C_s1 R1C_s2 R2C_1024_s0 R2C_1024_s1 R2C_1024_s2 \
  --out "$OUT_ROOT/results/m1_rfdetr"
```

**Gate:** adopt a mode if it raises R@P≥0.90 or AGDD crack recall by > 1 SD without lowering R@P≥0.85 by more than 0.01. If adopted, it becomes the Track C default in `run_eval.py` and `predict.py` (one constant, no new flag), and every later E7-family eval uses it.

#### 1.2 E9 — CUBIT pre-training for RF-DETR · #18, E5 result

**Code** (`train/train_rfdetr.py`; key names copied from `train_yolo.py`):

| Key | Behaviour |
|---|---|
| `data:` | Path to a `data.yaml`, same meaning as in `train_yolo.py`. `build_dataset` reads its `train`/`val` image folders and hard-links them into the run's `dataset/` folder, instead of materialising the glass weighting list. This handles both layouts on disk: `cubit_tiles` (`train/images`) and `cardd` (`images/train`). |
| `subsample:` | Cap on train images, chosen with `protocol.spread()`. Needed because CUBIT has 58,844 tiles (see budget). |
| `pretrain_weights:` | Checkpoint passed to the variant class instead of the COCO default; also sets `--pretrain` in the eval hook. |
| `eval: false` | Skip the `run_eval` hook, as in `train_yolo.py`. |

**Configs**

```yaml
# configs/e9_pre_cubit_rfdetr.yaml
base: e7_rfdetr_seg.yaml
exp_id: E9pre
data: ${DATA_ROOT}/extras/cubit_tiles/data.yaml
subsample: 8000
epochs: 10
eval: false
notes: "CUBIT crack pre-training for RF-DETR"

# configs/e9_rfdetr_cubit_ft.yaml
base: e7_rfdetr_seg.yaml
exp_id: E9
pretrain_weights: ${OUT_ROOT}/runs/E9pre_s0/checkpoint_best_total.pth
notes: "CUBIT pre-train -> glass fine-tune (RF-DETR)"
```

**Tests** (`tests/test_train_rfdetr.py`, mocking `rfdetr` as the existing tests do): `data:` links both folder layouts and skips the weighting list; `subsample` caps and is deterministic; `pretrain_weights` reaches the constructor; `eval: false` skips the hook.

**Check in the smoke run:** CUBIT has 1 class and the glass core has 4. Confirm RF-DETR re-initialises its class head when `num_classes` changes.

```bash
M=glass_crack_models.train.train_rfdetr
bash "$CODE_DIR/scripts/tide/job.sh" start E9pre_s0_smoke $M --config e9_pre_cubit_rfdetr.yaml --seed 0 --smoke --device cuda --workers "$WORKERS"
bash "$CODE_DIR/scripts/tide/job.sh" start E9pre_s0 $M --config e9_pre_cubit_rfdetr.yaml --seed 0 --device cuda --workers "$WORKERS"
for S in 0 1 2; do bash "$CODE_DIR/scripts/tide/job.sh" start E9_s$S $M --config e9_rfdetr_cubit_ft.yaml --seed $S --device cuda --workers "$WORKERS" --compute-units "TIDE $GPU_NAME"; done
```

**Gate:** standard adoption gate vs E7. Pass → E9 becomes the Track C recipe for 2.2 and 4.1. Fail → record the null result and keep E7.

#### 1.3 E10 — CarDD pre-training for RF-DETR (conditional)

Run only if E9 passes. Same configs with `data: ${DATA_ROOT}/extras/cardd/data.yaml` (1,077 train images, so no `subsample`) and `exp_id: E10pre` / `E10`. No new code. **Gate:** standard, vs the E9 recipe.

### Workstream 2 — Real-domain validation

#### 2.1 Curtain-wall pane-level external test · #12, #2, #9

The end-state is curtain-wall inspection, and V4 had no curtain-wall test. Two sets are already on disk from `scripts/fetch_roboflow.py`, de-duplicated against the glass core and AGDD:

| Set | Images | With broken panes | Intact | Labels |
|---|---|---|---|---|
| `extras/curtainwall_test/test` (skyvision) | 78 | 68 | 10 | broken-pane polygons |
| `extras/broken_pane/test` (tongji + spman) | 68 | 50 | 18 | broken-pane polygons (a few boxes) |

The labels outline whole broken panes, not crack lines, so this test answers two questions only: does the model fire on real broken curtain-wall glass, and does it raise false alarms on intact façades (reflections, mullions, sealant)?

**Code:** new `eval/panes.py` (~50 lines). Reuse `data.rasterize.read_yolo` and `polygon_to_mask`, `eval.regions.extract_regions`, `eval.bootstrap.cluster_bootstrap`, `paths.data_root()`.

| Metric | Definition |
|---|---|
| `pane_recall` | Share of GT panes containing ≥ `MIN_REGION_PX` predicted pixels at the frozen operating point. 95% CI by image-cluster bootstrap. |
| `outside_fp100` | Predicted regions with < `MIN_REGION_PX` inside any pane, per 100 images |
| `intact_alarm` | Share of intact images (empty label file) with any predicted region |

Wire it into `run_eval.py` exactly like AGDD: a `--skip-panes` flag; a cache at `cache/panes_<set>.npz` keyed like the others; `res["panes"][<set>]` in `summary.json`; `panes_<set>_<metric>` columns in `results.csv` (the CSV writer already extends its header). In `compare_runs.py`, add the three metrics per set to the external-sets table. No new constants: the hit rule reuses `MIN_REGION_PX`.

**Tests:** a synthetic image with one pane polygon and a predicted line inside → `pane_recall` = 1; a line outside → counted in `outside_fp100`; an empty label file with a prediction → `intact_alarm` = 1.

**Run:** re-score existing checkpoints with `--reuse-cache` so only the new sets are predicted: E1, E5, E7 (3 seeds each), plus any adopted 1.1 mode. Every later run gets pane metrics automatically.

**Gate:** none; this step is measurement. The numbers feed the hard-negative decision in §8 and the deployment claim in §6.

#### 2.2 E8 — crack/scratch label audit · V4 M3

The merged dataset (`processed/glass_merged_seg`, 4 classes: 0 bubble, 1 crack, 2 inclusion, 3 scratch) only exists on TIDE; it is unzipped from `bundle_colab.zip`. So the sheets are built there and the fixes are applied there.

**Code:**

- Add `--classes` to `scripts/label_audit_sheet.py` (instances mode keeps only those class ids). Without it the sheets mix in bubbles and inclusions.
- New `scripts/apply_audit.py` (~40 lines). It reads a decisions CSV keyed by `index.csv`'s image and instance, and writes a corrected copy, `processed/glass_merged_seg_v2`. It applies two verdicts automatically: `relabel` (crack ↔ scratch) and `delete` (not a defect). It lists `redraw` items for manual fixing in CVAT/Roboflow.
- One constant in `paths.py` selects the merged folder name, so the switch to v2 is a one-line change.

**Procedure:**

1. On TIDE, build sheets for crack and scratch in train, valid and test, then download `outputs/audit/`:

   ```bash
   for SPLIT in train valid test; do
     "$PY" scripts/label_audit_sheet.py --images "$DATA_ROOT/processed/glass_merged_seg/$SPLIT/images" \
       --labels "$DATA_ROOT/processed/glass_merged_seg/$SPLIT/labels" --mode instances --classes 1 3 \
       --out "$OUT_ROOT/audit/$SPLIT"
   done
   ```

2. Review at least 100 crack and 100 scratch instances. Record each verdict (`ok`, `relabel`, `delete`, `redraw`) in `docs/audit/e8_decisions.csv`. It is small, so commit it for reproducibility.
3. On TIDE, run `scripts/apply_audit.py` and fix any `redraw` items by hand. Rebuild the linear set and weighting lists (`python -m glass_crack_models.data.relabel_classes`), then switch the `paths.py` constant to v2. Keep v1 untouched.
4. **If any test labels changed, re-score every reported checkpoint** (eval only, no retraining) before comparing anything. Otherwise old and new rows are measured against different answer keys.
5. Train E8 on the winning Track C recipe (E9 if it passed, else E7), 3 seeds.

**Config:** `configs/e8_rfdetr_audited.yaml`, with `base:` set to the winning Track C config and `exp_id: E8`. The dataset change comes from the paths constant, not a new key.

**Gate:** standard, vs the winning recipe re-scored on the v2 test labels. Also report the audit itself (share of instances changed, by type); that number belongs in the report whether or not E8 passes.

### Workstream 3 — Track B for the academic comparison

#### 3.1 E3c — clDice loss · #45, #58

**Code** (`train/semseg_common.py`): `soft_skeleton()` and `cldice_loss()` following #45 (max-pool soft erosion/dilation, about 25 lines, no new dependency). Register `bce_dice_cldice` in `make_loss` as `bce + dice + w·cldice`, with `w` from config key `cldice_weight` (default 0.5). In `compare_runs.py`, add `cldice` to the `test_{k}@op` loop; `metrics.py` already computes it.

```yaml
# configs/e3c_unet_r34_cldice.yaml
base: e3_unet_r34.yaml
exp_id: E3c
loss: bce_dice_cldice
cldice_weight: 0.5
notes: "U-Net R34 + clDice"
```

**Tests:** loss ≈ 0 when the prediction equals a thin target; ≈ 1 when disjoint; finite gradient.

```bash
for S in 0 1 2; do bash "$CODE_DIR/scripts/tide/job.sh" start E3c_s$S glass_crack_models.train.train_semseg \
  --config e3c_unet_r34_cldice.yaml --seed $S --device cuda --workers "$WORKERS" --compute-units "TIDE $GPU_NAME"; done
```

**Gate:** fixed if best test precision ≥ 0.80 on at least 2 of 3 seeds (so R@P≥0.85 exists). If not, run **E3d** once: E3c with `arch: deeplabv3plus` (the architecture #2 uses; `smp.create_model` already supports it), 3 seeds. Then freeze Track B whatever the result, and report the best Track B row.

### Workstream 4 — Deliverable and report

#### 4.1 `predict.py` on the final Track C checkpoint

`predict.py` already routes through `load_predictor`, so RF-DETR should work without changes. Verify that it does:

1. Run on 5 curtain-wall test images and one full-resolution photo (≥ 4000 px) on GPU and CPU.
2. Confirm it reads the run's `operating_point.json` and writes overlays and masks.
3. Record seconds per image.
4. Add a CLI smoke test with a mocked RF-DETR predictor.

If 1.1 adopted a magnified mode, `predict.py` must use the same mode as `run_eval`. Share the constant; do not duplicate it.

#### 4.2 Report tables

Generate from `compare_runs` only; no hand-edited numbers.

| Table | Content |
|---|---|
| T1 | Architecture comparison: E1, E3 or E3c/E3d, E7, plus E9 if adopted |
| T2 | Track A ablations: E1, E4, E4b, E5; the M1 rows |
| T3 | Track C improvements: E7, R1C, R2C_1024, E9, E10, E8 (those that were run) |
| T4 | External: AGDD per view, curtain-wall pane metrics |
| T5 | Label audit summary |
| T6 | Inference speed (seconds per image from `eval_minutes`, plus 4.1) |

Cite only ✅ entries in `docs/literature.md`, and confirm the 24 ⚠️ entries before submission.

**Gate (end of V5):** see §7.

---

## 5. Experiment register (V5)

| ID | Change | Seeds | Compared with | Step | New code |
|---|---|---|---|---|---|
| R1C | E7 weights, `--imgsz 1280` tiled | 3 (eval only) | E7 | 1.1 | none |
| R2C_1024 | E7 weights, `--imgsz 1024 --whole` | 3 (eval only) | E7 | 1.1 | none |
| E9pre | RF-DETR on 8k CUBIT tiles, 10 epochs | 1 | — | 1.2 | `data`, `subsample`, `pretrain_weights`, `eval` |
| E9 | E7 recipe from E9pre | 3 | E7 | 1.2 | — |
| E10pre / E10 | CarDD instead of CUBIT (only if E9 passes) | 1 / 3 | E9 | 1.3 | none |
| E8 | Winning Track C recipe on audited labels | 3 | winner, re-scored | 2.2 | `--classes`, `apply_audit.py`, `paths.py` constant |
| E3c | U-Net + clDice | 3 | E3 | 3.1 | clDice loss |
| E3d | E3c with DeepLabV3+ (only if E3c fails) | 3 | E3 | 3.1 | none |
| — | Pane metrics on E1, E5, E7 and all new runs | eval only | — | 2.1 | `eval/panes.py` |

---

## 6. Compute budget and schedule

Rates measured on the L40: E7 ≈ 2.2 min/epoch on the 1,378-image balanced list (≈ 2 h per 50-epoch run); `run_eval` ≈ 2.5 min per checkpoint. The E9pre time is extrapolated from the same per-image rate.

| Item | Runs | GPU time |
|---|---|---|
| 0.2 + 2.1 re-scoring | ~10 evals | ~0.5 h |
| 1.1 | 6 evals | ~0.5 h |
| 1.2 E9pre (8k tiles × 10 epochs) + smoke | 1 + 1 | ~2.5 h |
| 1.2 E9 | 3 | ~6 h |
| 1.3 E10 (conditional) | 1 + 3 | ~8 h |
| 2.2 E8 + re-scoring | 3 + ~12 evals | ~6.5 h |
| 3.1 E3c (+ E3d) | 3 (+3) | ~1 h (+1 h); U-Net epochs take ~11 s and early-stop |
| **Total** | | **~17 h, or ~26 h with both conditionals** |

Every job fits inside one 12 h session. Do not raise `subsample` above ~25k without checking this.

**Disk:** RF-DETR writes a 570 MB `checkpoint_<n>.ckpt` every 10 epochs (≈ 2.9 GB per run). Delete the periodic checkpoints once `train_done.json` exists, keeping `checkpoint_best_total.pth` and `last.ckpt`. If the `rfdetr` 1.12.1 train call accepts a checkpoint-interval argument, pass it through the config instead. Check this during 0.5.

**Order:**

| Session | Where | Work |
|---|---|---|
| A | Laptop | 0.1–0.5: commit, merge, V5 code PR, unit tests |
| B | TIDE | 0.2 · 2.1 re-scoring · 1.1 · 2.2 step 1 (audit sheets) · E9pre smoke · E9pre |
| C | TIDE | E9 × 3 · E3c × 3 |
| D | Laptop, in parallel with B and C | 2.2 review of the sheets built in session B (human time, the critical path for E8) |
| E | TIDE | E8 re-scoring + E8 × 3 · E10 if E9 passed · E3d if needed |
| F | Laptop | 4.1, 4.2 · update `NEXT.md` and `README.md` |

---

## 7. Definition of done

1. `models` merged; V5 code merged with tests passing.
2. E7-family magnified-inference decision recorded (1.1).
3. E9 decision recorded; E10 run or explicitly skipped.
4. Curtain-wall pane metrics reported for E1, E5 and the final Track C model.
5. Label audit complete; E8 trained and compared on the audited test labels.
6. Track B frozen with its best row (E3c or E3d) in T1.
7. `predict.py` produces overlays from the final checkpoint on a full-resolution façade photo, with timing.
8. Tables T1–T6 generated from `compare_runs`; `NEXT.md` and `README.md` point to V5.

---

## 8. Risks and decision points

| Risk | Mitigation |
|---|---|
| RF-DETR fails to swap the 1-class CUBIT head for 4 classes | Caught by the E9pre → E9 smoke. Fallback: pre-train on CUBIT remapped to class id 1 (crack) in a 4-name `data.yaml`. |
| Audit changes test labels | Re-score every checkpoint on v2 labels before any comparison (2.2 step 4). |
| Pane test is coarse (whole panes, few images) | Report it as an external sanity check with CIs, never as a selection metric. |
| E7 shows many false alarms on intact façades (2.1) | If `intact_alarm` > 0.3 or `outside_fp100` exceeds E1's, add one conditional run, **E11** = winning Track C recipe + hard negatives at 10% (not E4b's 30%), using the existing `hard_negatives` mechanism ported from `train_yolo.py`. |
| Seed variance hides small gains | Keep 3 seeds and the 1-SD gate; report CIs. |
| TIDE session ends mid-run | `job.sh` + resume from `last.ckpt` already handle it; re-run the same command. |
| `rfdetr` / `transformers` drift | Versions pinned in `scripts/tide/setup.sh` (`rfdetr[train]==1.12.1`, `transformers 5.14.1`, `torch 2.5.1+cu121`); do not upgrade during V5. |

---

## 9. Out of scope for V5

New YOLO recipes; blur/JPEG augmentation and GAN deblurring (#7); SAM/LoRA adapters (#23–27); Mamba segmenters (#28–31, #57); diffusion synthesis (#33, #34a); self-supervised pre-training (#32); adversarial defense (#1); V1 AGDD dual-view filter; two-stage pane-then-defect pipeline (#2, #9, #59); physical crack measurement and 3D mapping (#5, #35–37, #62); special illumination (#38, #40); training on `broken_pane` or `windshield` (pane-level or off-domain labels); GSDNet/CGD acquisition; NCUGD. Reasons are in the literature-methods plan.
