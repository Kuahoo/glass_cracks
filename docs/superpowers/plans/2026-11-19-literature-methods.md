# Literature-Driven Methods Plan (v4 → v5)

> **For agentic workers:** execute steps in order. Each step has a gate; do not start the next step until the previous gate is decided. Rules: DRY, KISS, YAGNI. Reuse existing config keys and CLI flags before adding new ones.

**Goal:** Take the methods from `docs/literature.md` that address a problem we can see in the v4 results, and drop the rest.

**Branch:** `models` (HEAD `ce1cd3c`). **Compute:** TIDE, 1× L40.

**Headline metric (unchanged):** recall @ P≥0.85 on the merged test set, mean ± SD over 3 seeds. Secondary: AGDD `images/` crack recall, PR area.

---

## Where we are (3 seeds each, refreshed 2026-11-19)

| Exp | Model | R@P≥0.85 | R@P≥0.90 | PR area | AGDD crack recall |
|---|---|---|---|---|---|
| E1 | YOLO26s-seg (baseline) | 0.825 ± 0.010 | 0.544 ± 0.114 | 0.828 ± 0.002 | 0.287 ± 0.072 |
| E5 | YOLO26s-seg, CUBIT pre-train | 0.845 ± 0.009 | 0.683 ± 0.132 | 0.837 ± 0.013 | 0.368 ± 0.174 |
| **E7** | **RF-DETR-Seg Large** | **0.860 ± 0.012** | **0.831 ± 0.024** | **0.877 ± 0.019** | **0.598 ± 0.080** |
| E3 | U-Net ResNet34 | 0.000 | 0.000 | 0.422 ± 0.034 | 0.299 ± 0.459 |
| E4 / E4b | YOLO + blur/JPEG aug / + hard neg | 0.549 / 0.259 | — | 0.788 / 0.765 | 0.310 / 0.276 |
| R1 (M1) | E1_s0, 2× magnified tiles | 0.817 | 0.715 | 0.806 | 0.621 |

What the literature explains:

- **E7 wins, mostly on transfer.** RF-DETR (#47) sits on DINOv2 (#49), and global attention is what glass needs (#44, #56). The largest gains are at high precision and on AGDD, the out-of-domain set.
- **E3 is not a threshold problem.** Its best test precision at *any* threshold is 0.58–0.68, with 56–104 false-positive regions per 100 images. Monotonic recalibration (temperature scaling, a new threshold) cannot move a PR curve, so it cannot fix this. The blobby, fragmented masks are the problem, which is the failure mode clDice (#45) and topology-aware losses (#58) target.
- **Magnification helps thin cracks.** M1 (`R1`) lifted R@P≥0.90 from 0.44 to 0.72 on the same YOLO weights, the effect SAHI (#55) and the high-resolution patch work (#20) describe. It has not been tried on E7.
- **Proxy pre-training helps a little.** CUBIT (#18) gave E5 +0.02 R@P≥0.85 and +0.14 R@P≥0.90 over E1. It has not been tried on E7.
- **Blur/JPEG augmentation hurts.** #7 treats UAV blur as a restoration problem, not an augmentation problem. Our E4 agrees: the augmentation cost 4 points of PR area.

---

## Step 0 — Refresh the comparison tables (no code)

`outputs/results/compare_runs.md` was written before E7_s2 finished, so it reports E7 with 2 seeds. Re-run it over every eval folder:

```bash
"$PY" -m glass_crack_models.eval.compare_runs
"$PY" -m glass_crack_models.eval.compare_runs --runs E1_s0 E1_s1 E1_s2 E3_s0 E3_s1 E3_s2 E7_s0 E7_s1 E7_s2 \
  --out "$OUT_ROOT/results/yolo_unet_rfdetr"
```

**Gate:** E7 row shows 3 seeds and matches the table above.

---

## Step 1 — Magnified inference for E7 (no code) · papers #55, #20

`run_eval --imgsz N` upsamples the image to N px on its long side and tiles it at 640, so `--imgsz 1280` doubles the pixels per crack. RF-DETR resizes each tile to its own input size internally, so the YOLO result may not carry over; that is what this step measures.

```bash
for S in 0 1 2; do
  CK="$OUT_ROOT/runs/E7_s$S/checkpoint_best_total.pth"
  "$PY" -m glass_crack_models.eval.run_eval --checkpoint "$CK" --exp-id R1C      --seed $S --imgsz 1280        --device cuda --notes "M1 on E7: 1280 tiled"
  "$PY" -m glass_crack_models.eval.run_eval --checkpoint "$CK" --exp-id R2C_1024 --seed $S --imgsz 1024 --whole --device cuda --notes "M1 on E7: 1024 whole"
done
"$PY" -m glass_crack_models.eval.compare_runs --runs E7_s0 E7_s1 E7_s2 R1C_s0 R1C_s1 R1C_s2 R2C_1024_s0 R2C_1024_s1 R2C_1024_s2 \
  --out "$OUT_ROOT/results/m1_rfdetr"
```

The cache key already includes `imgsz`/`whole`, and ablation runs do not overwrite the checkpoint's `operating_point.json`.

**Gate:** adopt a mode as E7's default inference if it raises R@P≥0.90 or AGDD crack recall by more than one SD **and** does not lower R@P≥0.85 by more than 0.01. If adopted, change only the default `imgsz`/`whole` used for Track C in `run_eval.py`; do not add a new flag.

---

## Step 2 — CUBIT pre-training for RF-DETR (E9) · paper #18, our E5

Two-stage, exactly like E5: pre-train on `extras/cubit_tiles`, then fine-tune on the glass core.

### Code (one file, two keys)

`glass_crack_models/train/train_rfdetr.py`, reusing the key names `train_yolo.py` already has:

1. `data:` — path to an existing YOLO-seg folder. When set, `build_dataset` uses it as is instead of materialising the weighting list. (CUBIT tiles have no `train_balanced.txt`.)
2. `pretrain_weights:` — checkpoint path passed to the variant class (`RFDETRSegLarge(pretrain_weights=...)`) instead of the COCO default.
3. `eval: false` — skip the `run_eval` hook for the pre-training stage, as in `train_yolo.py`.

Pass `--pretrain cubit` to the eval hook when `pretrain_weights` is set, so `results.csv` records it.

### Configs

```yaml
# glass_crack_models/configs/e9_pre_cubit_rfdetr.yaml
base: e7_rfdetr_seg.yaml
exp_id: E9pre
data: ${DATA_ROOT}/extras/cubit_tiles
eval: false
epochs: 10            # 58,844 tiles; one seed
notes: "CUBIT crack pre-training for RF-DETR"

# glass_crack_models/configs/e9_rfdetr_cubit_ft.yaml
base: e7_rfdetr_seg.yaml
exp_id: E9
pretrain_weights: ${OUT_ROOT}/runs/E9pre_s0/checkpoint_best_total.pth
notes: "CUBIT pre-train -> glass fine-tune (RF-DETR)"
```

Check before relying on it: CUBIT has 1 class and the glass core has 4. Confirm in the `--smoke` run that RF-DETR re-initialises the class head when `num_classes` changes and does not error or silently keep 1 class.

### Tests

Add to `tests/test_train_rfdetr.py`: `data:` skips materialisation and points `data.yaml` at the given folder; `pretrain_weights` reaches the model constructor (mock the class, as the existing tests do).

**Gate:** E9 (3 seeds) replaces E7 as the Track C recipe only if R@P≥0.85 improves by more than one SD and AGDD crack recall does not drop. Otherwise record the null result and keep E7.

---

## Step 3 — clDice loss for Track B (E3c) · papers #45, #58

Track B stays for the academic cross-architecture comparison, but today it cannot be compared on the headline metric at all. clDice penalises breaks in the predicted skeleton, which targets the fragmented, blobby masks behind E3's false-positive regions.

### Code

`glass_crack_models/train/semseg_common.py`:

1. Add `soft_skeleton(x, iters)` and `cldice_loss(logits, target)` following the reference formulation in #45 (iterative soft erosion/dilation with max-pooling; about 25 lines, no new dependency).
2. Register `bce_dice_cldice` in `make_loss`: `bce + dice + λ·cldice`, with `λ = 0.5` as a config key `cldice_weight` (default 0.5).

`glass_crack_models/eval/compare_runs.py`: add `cldice` to the `test_{k}@op` loop so the topology metric already computed by `metrics.py` shows up in the tables.

### Config

```yaml
# glass_crack_models/configs/e3c_unet_r34_cldice.yaml
base: e3_unet_r34.yaml
exp_id: E3c
loss: bce_dice_cldice
cldice_weight: 0.5
notes: "U-Net R34 + clDice"
```

### Tests

`cldice_loss` is ~0 for a prediction equal to a thin target, ~1 for a disjoint prediction, and back-propagates a finite gradient.

**Gate:** E3c counts as fixed if its best test precision reaches 0.80 (so R@P≥0.85 is defined) on at least 2 of 3 seeds. If it does not, run the zero-code fallback once — `arch: deeplabv3plus` in the same config (the architecture #2 uses) — and then stop working on Track B.

---

## Not adopted, and why

| Method (papers) | Decision | Reason from our data |
|---|---|---|
| Blur/JPEG augmentation, GAN deblurring (#7) | Drop | E4 lost 4 points of PR area. Deblurring needs paired blurry/sharp UAV glass images we do not have. |
| Hard-negative fraction tuning (#12) | Defer | E4b cut FP/100 to 4.3 but recall to 0.26. Whether that trade is worth it depends on real UAV curtain-wall false positives, and the curtain-wall test set (plan §5) does not exist yet. |
| SAM / CrackSAM / LoRA adapters (#23–27, #63) | Defer | E7 already uses a foundation backbone (DINOv2). SAM would be a second foundation track with adapter code. Revisit only if E7 plateaus. |
| Mamba segmenters (#28–31, #57, #58) | Skip | Edge deployment is not a requirement; adds CUDA-kernel dependencies. |
| Diffusion synthesis (#33, #34a) | Skip | Linear defects are not the rare class in our data; recall is limited by false positives and resolution, not class balance. |
| Self-supervised pre-training (#32) | Skip | No large unlabeled glass pool; DINOv2 already supplies self-supervised features. |
| Adversarial defense (#1) | Skip | No adversarial threat model for this inspection task. |
| Two-stage pane mapping (#2, #9, #59) | Defer | Needs UAV façade imagery; revisit with the curtain-wall test set. |
| Crack quantification, 3D mapping (#5, #35–37, #62) | Defer | Physical width/length needs ground-sample distance from flight metadata; no deliverable needs physical units yet. |
| Special illumination (#38, #40) | Out of scope | Acquisition hardware, not a model change. |

---

## Paper-writing follow-ups

- Cite only ✅ entries in `docs/literature.md`. Before submission, open the 24 ⚠️ links and either confirm or remove them.
- Cite #47 (RF-DETR), #48 (YOLO26), #49 (DINOv2), #50 (U-Net) for the three tracks, and #51–54 plus #18, #19, #40 for every dataset used.
- Cite #55 (SAHI) for tiled inference and #61 for the PR-based evaluation protocol.

---

## Order and effort

| Step | New code | TIDE work | Depends on |
|---|---|---|---|
| 0 Refresh tables | none | ~1 min | — |
| 1 E7 magnified inference | none | 6 eval runs | 0 |
| 2 E9 CUBIT → RF-DETR | 3 config keys + 2 tests | 1 pre-train + 3 fine-tunes | 1 |
| 3 E3c clDice | 1 loss + 1 column + 3 tests | 3 U-Net runs | independent; lowest priority |
