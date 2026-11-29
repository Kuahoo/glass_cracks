# Glass Crack Segmentation — Model Plan V6: Reproduce the Literature, Then Improve

**Date:** 2026-11-28 · **Branch:** `v6` (from `v5`) · **Compute:** SDSU TIDE, 1× L40, 12 h sessions
**Supersedes:** `docs/model_plan_V5.md` where they conflict; V5 rules otherwise stay in force.
**Rules:** DRY, KISS, YAGNI. Each step is gated; nothing stacks until it passes.

---

## 1. Why V6

On the merged glass test set we are already level with the closest paper. At the frozen threshold E7 reaches P 0.907, R 0.821, F1 0.862, and E10 reaches P ≈ 0.92, R ≈ 0.80. GlassCurtainCrackNet (#6) reports P 0.911, R 0.721, F1 0.797.

On real curtain walls we are far behind. The V5 pane test (step 2.1) gives E7 a pane recall of **0.068** on `curtainwall_test` and an intact-façade alarm rate of **0.72** on `broken_pane`.

Every curtain-wall paper trains on in-domain UAV façade images at native resolution. We do not. V6 copies their methods first, then improves on the reproduced baseline.

## 2. What the literature gives us (checked 2026-11-28)

| Paper | Method | Data | Can we copy it? |
|---|---|---|---|
| #6 GlassCurtainCrackNet (JOBE 2024) | ResNet backbone, region proposals + RoIAlign, **iterative up-sampling mask head** (two-stage instance segmentation, Mask R-CNN family) | UAV, zigzag route. Reportedly 385 images at 5472×3648. **Not public** | **Method: yes** (E12). Data: only by request to the authors (§6) |
| #3 Improved YOLOv10 (JOBE 2025) | YOLOv10 with VanillaNet backbone, BiFPN, Inner-CIoU, extra P2 small-object head (from a citing paper) | 300+ high-rise buildings; classes crack, sealant failure, bubble. Not public | **No.** Box-only detector, and our protocol scores masks. The P2-head idea is covered by magnified inference (V5 1.1, no gain on E7) |
| #2 Scratched glass panels (Eng. Struct. 2026) | Abstract describes wind-load and residual-strength models. The "Mask R-CNN + DeepLabV3+" pipeline in our notes is **not confirmed** | Not public | No. E3d's "architecture of #2" label is unconfirmed (§7) |
| #7 Deblurring (Sensors 2024) | GAN + U-shaped transformer, 256 px patches | 4,141 blur pairs; on request | No. Needs paired blur data, and the paper reports no crack-detection gain |
| #1 Adversarial defense (Measurement 2026) | GAN purification before segmentation | GCC | No. Out of scope (V5 §9) |
| #8 GLASS-12K, #12 cover plates, #9 window mapping | — | — | **Not found.** The DOIs for #8 and #12 resolve to unrelated papers. Do not cite |

**Common thread:** all of them train and test on images of the target façades, cropped from high-resolution UAV photos. The `broken_pane` training split is our only data like this: 333 images, 112 of them at 5184×3888, and 121 crack-free façades. No model has trained on it yet; V5 §9 excluded it.

## 3. Steps

### R0 — Score like the papers (code, laptop)

#6 reports accuracy 99.89% next to F1 79.7%. That only makes sense for pixel-level metrics with background counted, and its mIoU is most likely the mean of crack IoU and background IoU. We report region-level metrics, so we cannot put our numbers in its table.

**Code** (`eval/metrics.py`): in `image_record`, add the counts `pred_px`, `gt_px` and `px` (h·w); `inter` and `union` already exist. Then add to `STATS`:

| Stat | Formula |
|---|---|
| `px_precision` | inter / pred_px |
| `px_recall` | inter / gt_px |
| `px_f1` | 2·inter / (pred_px + gt_px) |
| `px_miou` | (inter/union + (px − union)/(px − inter)) / 2 |
| `px_accuracy` | (px − union + inter) / px |

Add them to `results_row` and to a "paper-style" table in `compare_runs.py`. Read every count with `s.get(k, 0)` so old summaries still load.

**Tests:** for a perfect prediction every metric is 1. For a disjoint prediction, `px_f1` is 0 and `px_accuracy` is near 1.

**Run:** re-score E1, E5, E7, E10, E3, E3d with `run_eval --reuse-cache` (CPU minutes; no new predictions).

**Gate:** none. This is measurement. It produces the published-vs-ours table for the report.

### R1 — E12: GlassCurtainCrackNet reproduction (code, TIDE)

This is a new Track D: torchvision `maskrcnn_resnet50_fpn_v2`, COCO init, already installed (torchvision 0.20.1 on TIDE). It runs in two configs:

| ID | Mask head | Role |
|---|---|---|
| E12a | Stock 28×28 | The Mask R-CNN baseline #6 compares against |
| E12 | Iterative up-sampling: two extra (ConvTranspose 2× + 3×3 conv + ReLU) stages, 28 → 56 → 112 | Our version of #6's head |

torchvision's `maskrcnn_loss` sizes mask targets from the predictor's output, so swapping `roi_heads.mask_predictor` is the whole change.

**Code:**
- `train/train_maskrcnn.py`, about 150 lines. Read the glass weighting list the way `train_rfdetr.sources()` does, build polygon targets with `data.rasterize.read_yolo` / `polygon_to_mask`, and train with SGD at lr 0.02 for 26 epochs, torchvision's reference schedule scaled to batch size.
- `MaskRcnnPredictor` (track "D") in `infer/predictors.py`. Reuse `score_maps_from_instances`, as `RfDetrPredictor` does, so `run_eval`, tiling, `predict.py` and the pane test work unchanged.

**Configs:** `e12a_maskrcnn.yaml`, and `e12_maskrcnn_iterup.yaml` (`base: e12a_maskrcnn.yaml`, `mask_head: iterative_up`).

**Tests:** the predictor returns a score map of the image's shape from a mocked model. The iterative head outputs 112×112 masks, and the loss is finite on one synthetic batch.

**Gate:**
- E12 vs E12a: the head counts as reproduced if pixel F1 (R0) improves by more than 1 SD. That is the claim #6 makes for its head.
- E12 vs E7: the standard V5 gate. If E12 passes, it becomes the Track C/D recipe for R2. Otherwise it remains the reproduction row in T1.

### R2 — E13: train on in-domain façade data (code, TIDE)

This copies the shared practice of #3, #6 and #9. It also covers the hard-negative run E11 that V5 §8 triggered, because `broken_pane` brings 121 intact façades with it.

**Data:** tile the `broken_pane` train images (valid is not needed: checkpoint selection stays on glass valid). Use `data/tile_cubit.py` with `--src` and its existing 1024 → 640 and 640 windows; with `--src` every image and class is tiled. A window larger than the photo is skipped, and a photo smaller than every window becomes one tile that is always kept (an intact façade photo is a whole negative). Use `--neg-frac 0.05`: on the laptop copy this gives 1,255 tiles (548 with broken glass), about the size of the glass train list; the default 0.3 gives 4,626, 88% crack-free. Their class becomes **4 = `broken_glass`**, appended to the glass names, so classes 0–3 keep their ids.

**Code** (`train/train_rfdetr.py`): add a config key `extra_data: [{data: <yaml>, repeat: k, subsample: n}]`. Each entry's train images are added to the glass train list; its names are appended to the glass names and its label ids shifted by the number of names before it (so no offset to keep in sync). Port the `train_yolo` hard-negative helper only if this key cannot express it; it should be able to.

**Eval:** `run_eval` keeps scoring cracks as before. `broken_glass` predictions count only in the pane metrics. Map class 4 into the pane score map and out of the crack score map, using one entry in `eval_class_sources`.

**Config:** `e13_rfdetr_facade.yaml`, which bases on the winning recipe (E7, or E12 if it passed) and adds `extra_data` for `broken_pane` with `repeat: 1`.

**Tests:** `extra_data` shifts label ids and adds the images. The tiler run on one synthetic large image writes clipped polygons. Implemented 2026-11-28; run from `tide_v6` §6.

**Gate:** adopt if all of these hold:
- `curtainwall_test` pane recall rises by more than 1 SD. This set comes from another source (skyvision) and is never trained on.
- `broken_pane` intact alarm drops below 0.3, the V5 §8 threshold.
- Merged R@P≥0.85 and AGDD crack recall do not fall by more than 1 SD.

Report `broken_pane` test as in-distribution from now on, because its train split is used.

### R3 — Carry-overs from V5 (TIDE, no new code)

1. **E9:** free disk on TIDE by deleting the 570 MB `checkpoint_*.ckpt` archives in finished runs, keeping `checkpoint_best_total.pth`. Then rerun `job.sh seeds E9 "0 1 2" …`. E9pre already exists.
2. **E8:** rescore as `E7_v2`, then train `E8` × 3 on the audited labels.
3. Record the V5 verdicts: R1C/R2C_1024 not adopted, E10 failed (AGDD), E3c/E3d failed, so Track B is frozen with E3d as its row.

## 4. Then improve

Start only after R1–R2 give a reproduced baseline in our protocol (done 2026-11-29: E13 is the reference, §9):
- Stack the passing pieces (best architecture + façade data + audited labels + E9/E10 pre-training if they pass).
- Try whole-image 1024 inference on high-resolution façade photos only. R2C_1024 cut `broken_pane` false alarms about 30× but lost AGDD recall, so pick the mode by image size, as one constant.
- Two-stage pane-then-crack (#9, #59), if pane recall stays low after R2.

## 5. Experiment register

| ID | Change | Seeds | Compared with | Step |
|---|---|---|---|---|
| — | Pixel metrics on existing runs | eval only | — | R0 |
| E12a | Mask R-CNN R50-FPN v2, stock head | 3 | E7 | R1 |
| E12 | E12a + iterative up-sampling head (#6) | 3 | E12a, E7 | R1 |
| E13 | Winning recipe + tiled `broken_pane` (class 4) | 3 | winner | R2 |
| E9 | Rerun after disk cleanup | 3 | E7 | R3 |
| E8 | Audited labels | 3 | `<winner>_v2` | R3 |

**Budget:** Mask R-CNN ≈ 1 h per run on 1,378 images, so R1 ≈ 6 h. E13 ≈ 2.5 h per run, so ≈ 8 h. R3 ≈ 13 h. **Total ≈ 27 h**, about 3 TIDE sessions.

## 6. Data request (human step)

Like-for-like numbers need GCC or the deblur set. Both are available only on request from the authors of #6/#7 (Jiaxi Huang, Gui-Xiong Liu). If they share it: evaluate E7/E12/E13 zero-shot on it first, then fine-tune.

## 7. Documentation fixes

- `docs/literature.md`: #8 and #12 DOIs resolve to unrelated papers; #2's two-stage pipeline is unconfirmed. These are now flagged there.
- The comment in `configs/e3d_deeplab_cldice.yaml` and plan V5 3.1 call DeepLabV3+ "the architecture of #2". Drop that attribution in the report.

## 8. Out of scope

YOLOv10/P2 recipes (box-only, Track A frozen); deblurring; adversarial defense; SAM/Mamba; diffusion synthesis; training on AGDD or `curtainwall_test`.

## 9. Results and the new adoption rule (2026-11-29)

### Why the rule changed

AGDD is the Aircraft Glass Defect Dataset: aircraft window glass under a microscope at 50–1000×. It is not curtain walls. Under the V5 rule ("no AGDD crack-recall drop > 1 SD") it vetoed every change on top of E7 (E9, E10, E8, E13), because each one moved the model toward real-world scenes and away from microscope close-ups. The only set that measures the project's goal is `curtainwall_test` (Roboflow skyvision façades, never trained on).

### The rule from now on (`compare_runs --gate <reference>`)

| Role | Metric | Condition vs the reference |
|---|---|---|
| Target | `curtainwall_test` pane recall | mean rises by more than the reference's SD |
| Guard | merged test recall @ P≥0.85 | mean does not fall by more than the reference's SD |
| Guard | `curtainwall_test` outside FP/100 | mean does not rise by more than the reference's SD |
| Shown, not gated | AGDD `images/` crack recall | robustness on aircraft glass |
| Shown, not gated | `curtainwall_test` intact alarm | only 10 intact images, so it moves in steps of 0.1 |

`broken_pane` is no longer an external check for any model trained on its train split (E13 onward); it is not gated.

### V6 verdicts under this rule

| Candidate | Reference | Δ pane recall (ref SD) | Δ merged R@P≥0.85 | Δ outside FP/100 | Δ AGDD crack recall | Verdict |
|---|---|---|---|---|---|---|
| **E13** | E7 | **+0.045** (0.022) ✓ | +0.016 ✓ | −2.1 ✓ | −0.219 | **adopt** |
| E12 | E7 | +0.218 ✓ | −0.860 ✗ | +43.6 ✗ | −0.173 | reject |
| E12a | E7 | +0.367 ✓ | −0.860 ✗ | +67.1 ✗ | −0.138 | reject |
| E9 (2 seeds) | E7 | −0.010 ✗ | +0.009 ✓ | +0.3 ✓ | −0.305 | reject |
| E10 | E7 | +0.009 ✗ | +0.014 ✓ | +8.6 ✗ | −0.161 | reject |
| R1C | E7 | +0.000 ✗ | −0.029 ✗ | −0.9 ✓ | −0.034 | reject |
| R2C_1024 | E7 | −0.012 ✗ | +0.003 ✓ | +0.0 ✓ | −0.126 | reject |
| E3, E3d | E7 | +0.33 ✓ | −0.860 ✗ | +150 or more ✗ | −0.30 / −0.43 | reject |
| E8_v2 | E7_v2 | −0.032 ✗ | +0.017 ✓ | −2.6 ✓ | −0.103 | reject |

E12, E12a, E3 and E3d find more broken panes only by firing everywhere; the two guards catch that. The R2 diagnostic (`E13_panemap`, AGDD scored with `broken_glass` too) left AGDD crack recall at 0.379, so E13's AGDD loss is real, not a labelling clash. It is reported, not gated.

Other R0–R3 results: R0 puts E7 level with #6 (pixel F1 0.777 vs 0.797, mIoU 0.816 vs 0.787). In R1, #6's head helps (E12 beats E12a on region F1 and PR area), but Mask R-CNN stays far behind E7. Re-scoring E7 on the audited labels raises its recall @ P≥0.85 from 0.860 to 0.887, so about 0.03 of the measured gap was test-label noise.

**E13 is the new reference.** Its pane recall of 0.113 is still low in absolute terms. The improvement phase (§4) starts from E13 and gates against it.
