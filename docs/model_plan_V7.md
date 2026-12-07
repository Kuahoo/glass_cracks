# Glass Crack Segmentation — Model Plan V7: Find the Small Broken Panes

**Date:** 2026-11-29 · **Branch:** `v7` (from `v6`) · **Compute:** SDSU TIDE, 1× L40, 12 h sessions
**Supersedes:** `docs/model_plan_V6.md` where they conflict; the V6 §9 adoption rule otherwise stays in force.
**Rules:** DRY, KISS, YAGNI. Each step is gated against the current reference; nothing stacks until it passes.
**Scope (2026-11-29):** commercial skyscraper curtain walls. Damage there is cracked or shattered glass that stays in the frame; panes with the glass missing (holes) are a real damage type but uncommon on commercial buildings, so they are **low priority**: reported (`curtainwall_v2` by damage type), not gated, and no step targets them now.

---

## 1. Where V6 left us

V6 reproduced the closest paper, then moved the target to curtain walls (V6 §9). **E13 is the reference:** the E7 recipe (RF-DETR-Seg Large) plus tiled `broken_pane` photos as class 4 `broken_glass`.

| Set (never trained on) | What it shows | E7 | **E13** |
|---|---|---|---|
| `curtainwall_test` (skyvision, 78 images, 112 panes) | 640 px collages of façade photos; most damage is **holes** (glass missing) | 0.068 ± 0.022 | **0.113 ± 0.014** |
| `curtainwall_tzb` (tiaozhanbei v7, 633 images, 854 panes) | close and mid-range photos of shattered panes | 0.134 ± 0.016 | **0.525 ± 0.021** |
| Merged glass test, recall @ P≥0.85 | glass defect close-ups | 0.860 ± 0.012 | 0.876 ± 0.011 |
| AGDD `images/` crack recall (shown, not gated) | aircraft glass under a microscope | 0.598 ± 0.080 | 0.379 ± 0.103 |

Pane recall is shown with mean ± SD over 3 seeds. A looser near-duplicate check (three crops, eight views, correlation ≥ 0.80) found no `curtainwall_tzb` image copied from E13's training photos, so its gain is genuine.

**The problem V7 has to solve: E13 finds half the cracked or shattered panes in `curtainwall_tzb` (0.525); the other half, and false alarms on intact skyscraper façades, are the work.** Its 11% on `curtainwall_test` turned out to be hole-type damage (S1′), which is low priority (see Scope). The draft of this plan blamed small, distant panes. The S1 check on 2026-11-29 (§3a) showed that was wrong.

Magnified inference does not fix this (2026-11-29, `--gate E13`):

| Mode | Δ `curtainwall_test` pane recall | Δ merged R@P≥0.85 | Δ outside FP/100 | Verdict |
|---|---|---|---|---|
| R1C: 640 px tiles over the image upscaled to 1280 | +0.018 (SD 0.014) ✓ | −0.030 ✗ | +1.7 ✗ | reject |
| R2C_1024: whole image at 1024 px | +0.009 ✗ | +0.006 ✓ | +0.4 ✓ | reject |

R1C's small curtain-wall gain, plus its AGDD recovery (+0.218), shows that scale matters. Changing it only at inference time costs precision on glass, so V7 changes scale during **training**.

## 2. Adoption rule from V7 on (`compare_runs --gate E13`)

Same as V6 §9, with the target moved to the set that shows skyscraper-type damage. Since 2026-11-30 (after the S1″ audit) the target is the audited tzb set's **in-scope** recall: cracked glass still in the frame, holes left out. `curtainwall_v2` is mostly holes (57 of 98 panes), so its recall is shown but does not decide; its false alarms are still guarded:

| Role | Metric | Condition vs the reference |
|---|---|---|
| Target | `curtainwall_tzb_v2` in-scope pane recall (473 panes: crack + shattered + partial; E13 0.856 ± 0.018) | rises by more than the reference's SD |
| Guard | merged test recall @ P≥0.85 | does not fall by more than the reference's SD |
| Guard | outside FP/100 on `curtainwall_v2` and `curtainwall_tzb_v2` | does not rise by more than the reference's SD |
| Guard | FP/100 on `facade_intact` test (265 intact glass façades, S3; split by building, F2) | does not rise by more than the reference's SD |
| Shown | `curtainwall_tzb_v2` crack and partial recall (E13's weak types), `curtainwall_v2` pane recall (mostly holes), AGDD `images/` crack recall, intact alarm on `curtainwall_v2` (12 images) and `facade_intact` (265 photos) | not gated |

**Precision steps** (P2, F2) only have to hold the target, not raise it. `compare_runs` still prints its usual verdict (which asks for a rise), so for them the rows decide: the precision metric they target improves by more than the reference's SD, and no gated row gets worse by more than the reference's SD.

Runs not yet scored on the v2 sets show "incomplete": re-score from cache (notebook §1b). The unaudited `curtainwall_tzb` is still scored and listed, not gated.

Both curtain-wall sets stay test-only. Training on any part of tiaozhanbei would turn `curtainwall_tzb` into an in-distribution set, as happened to `broken_pane`.

## 3. Steps

### 3a. S1 check (2026-11-29): the gap is damage type and labels, not scale

- **Pane size is not the difference.** Pane side as a share of the image side (√area): `broken_pane` train median 0.82; `curtainwall_test` 0.48 (10th percentile 0.17); `curtainwall_tzb` 0.56 (10th percentile 0.14). `curtainwall_tzb` has *more* small panes, and E13 does well on it.
- **E14 as drafted cannot work.** All 112 photos at 5184×3888 in `broken_pane` train are intact façades (tongji); every broken pane is in the 212 smaller photos. A 2048 px window adds 75 tiles, 8 with damage.
- **`curtainwall_test` is a different kind of damage.** All 68 labelled images were checked by eye. Most broken panes are **holes**: large dark voids where glass is missing, often with smooth, uniform edges; several images look synthetic. `broken_pane` and `curtainwall_tzb` show **shattered or crazed glass still in the frame**. E13 learned the second kind.
- **`curtainwall_test` labels are noisy.** Each image is a collage: a main photo plus strips of other numbered photos ("21", "46", …). About a dozen outlines hug the image border around a strip or the whole image. Several visible broken panes are not labelled (e.g. sheet indices 14, 23, 31, 32, 57, 61, 64), so hits on them count as outside false alarms. Image 0 outlines every window of a residential block.

So the 0.113 means "finds about one in nine **hole-type** panes, under noisy labels". The S1 and S2 below are replaced by S1′ and S2′ until the set is cleaned and the misses are confirmed to be holes.

### S1′ — Clean `curtainwall_test` and confirm what E13 misses (laptop + eval only)

1. Audit the 112 outlines with the E8 sheet tool (`label_audit_sheet.py`, instances mode): `ok`, `delete` (border strips, intact windows), `redraw`; add outlines for unlabelled broken panes. Build `curtainwall_test_v2`; never train on it.
2. Tag each kept pane `hole` or `shattered`, and report E13's pane recall per tag from the cached maps (re-score with `--reuse-cache`, CPU only).

**Gate:** none (measurement). If E13's misses are mostly holes, S2′ follows.

**Result (2026-11-29, `tide_v7` §1, 3 seeds each):**

| Pane recall on `curtainwall_v2` | E7 | E13 |
|---|---|---|
| all (98 panes) | 0.065 ± 0.012 | 0.116 ± 0.012 |
| hole (57) | 0.029 ± 0.010 | **0.000 ± 0.000** |
| both: hole + cracks (36) | 0.120 ± 0.032 | 0.176 ± 0.032 |
| shattered (5) | 0.067 ± 0.115 | **1.000 ± 0.000** |

E13 still passes the §2 gate against E7 on the audited set (+0.051 on `curtainwall_v2`, +0.391 on `curtainwall_tzb`), so it stays the reference. It finds every shattered pane and **none of the 57 pure holes** in any seed. Its whole `curtainwall_v2` gap is hole-type damage, which is uncommon on commercial buildings (see Scope), so S2′ is deferred. Shattered has only 5 panes, so its 1.000 is a small-sample number.

### S2′ — deferred: hole-type damage is low priority (2026-11-29)

S1′ showed E13 misses every hole pane. Holes do happen but are uncommon on commercial buildings, so no step targets them now; `curtainwall_v2 hole` recall stays in every report, and S2′ can return if that changes. Any future source needs close-ups where the window damage is visible. The Ukrainian Building Damage Assessment System (Kaggle; war-damaged, largely destroyed buildings, windows 30–100 px wide) was considered for it and rejected.


### S1″ — Tag `curtainwall_tzb` by damage type (2026-11-30; laptop, human tagging)

**Why.** A per-pane diagnostic of E13 on `curtainwall_tzb` (cached maps, 3 seeds; scripts and outputs in `outputs/audit/curtainwall_tzb/e13_diag/`) found:

- **Not a threshold problem.** 72% of missed panes have a maximum score < 0.05 inside the pane. Lowering the threshold from 0.4 to 0.2 adds 0.04 pane recall for +2.1 outside FP/100; at 0.05 recall is 0.655 for 17.4 FP/100.
- **All or nothing per photo.** E13 finds every pane in 408 of 633 photos and none in 217 (seed 0); 383 panes are hit by all 3 seeds, 338 by none.
- **The misses are mostly holes.** A 48-photo random sample of all-miss photos, by eye: about 60% holes or knocked-out windows (old industrial and residential buildings, stock photos), about 20% in-scope cracked glass (radial impact cracks on clear glass, best scores 0.04–0.32; shattered panes in multi-pane façade views), about 15–20% doubtful labels (boxes on blank wall, news photos with red circles, near-duplicates). The hits are close-up, single-pane, fully crazed tempered glass, like `broken_pane`.
- Pane size looks decisive (side > 0.7 of the image: recall 0.84; 0.1–0.3: about 0.13), but small panes are mostly in multi-window hole photos, so size and damage type are confounded until the set is tagged.

So 0.525 mixes in-scope damage with hole-type damage that S1′ showed E13 never finds. The target cannot tell E14 apart from "no change" while half of it is holes.

**Steps.**
1. Draft (done): `outputs/audit/curtainwall_tzb/instances/` (72 sheets, 854 panes) and `tzb_draft.csv`, every row `ok`, damage blank. The draft is **blind**: no E13 score or hit is shown, so the tags do not follow the model.
2. Tag every pane in `verdict_ui` with **one damage type** (scheme revised 2026-11-30, below); verdict `d` delete for a bad outline (blank wall, intact pane, collage strip), `w` redraw. Export to `docs/audit/tzb_decisions.csv`; redraws via `redraw_ui.py` into `docs/audit/tzb_redraws.json`.
3. Build `curtainwall_tzb_v2` with `audit_panes --src … --out … --drop-emptied` (registered in `PANE_SETS`); zip it for TIDE and re-score E7/E13 with `--reuse-cache` (CPU).

**Damage types (revised 2026-11-30).** S1′'s hole / shattered / both had no place for a plain crack, so cracks were tagged shattered. Damage type is a tag, not a model class: the model keeps one `broken_glass` class (as #6 keeps one `crack` class and uses its simple / complex / reflection types only to break down results); `audit_panes` writes the type as the test label's class id so the pane metrics report recall per type. One type per pane:

| Key | Type | Looks like | In scope |
|---|---|---|---|
| 1 | `crack` | all glass in the frame; you can trace each crack line (one line, a few branches, a star with a few arms) | yes |
| 2 | `shattered` | all glass in the frame; too many lines to trace (crazed, spiderweb with rings, tempered-glass "dice", whitened) | yes |
| 3 | `partial` | some glass gone, cracked glass still covers a visible part of the frame (S1′'s `both`, read as `partial`) | yes |
| 4 | `hole` | glass gone: empty or boarded frame, at most a few shards at the edges | no, reported only |
| 5 | `none` | intact; use with `d` delete | — |

Decide in this order: (1) a damaged glass pane at all? if not `d`; wrong outline `w`. (2) Glass missing? with cracked glass left → `partial`, without → `hole`. (3) All glass there: can you count the cracks in about 10 seconds? yes → `crack`, no → `shattered`. Can't tell crack from shattered (small pane in a wide view): `shattered` plus a note, so the in-scope total stays right. In `verdict_ui`, filter `f` → "damage: …" re-checks one type at a time; the class picker is hidden for single-class sets. `curtainwall_v2`: only its 5 `shattered` panes need a second look (crack or shattered); hole and both carry over. Rebuild both v2 sets after tagging; `panes.py` reports `pane_recall_<type>` and `pane_recall_inscope` (`IN_SCOPE` = crack + shattered + partial).

**Result (2026-11-30).** All 854 tzb outlines reviewed (`docs/audit/tzb_decisions.csv`, no redraws): 637 kept, 217 deleted. 76 images had every outline deleted. Most of them still show damage (holes in old non-curtain-wall buildings, a few real cracks; sheets in `outputs/audit/curtainwall_tzb/intact_check/`), so "delete" there meant out of scope, not intact. Built with `--drop-emptied`, which leaves them out (false alarms on intact glass are measured on `facade_intact`). `curtainwall_tzb_v2`: 557 images, 637 panes. E13 from cached maps (3 seeds, frozen thresholds):

| Type | Panes | E13 recall |
|---|---|---|
| shattered | 340 | 0.926 ± 0.011 |
| crack | 40 | 0.692 ± 0.104 |
| partial | 93 | 0.667 ± 0.022 |
| hole | 164 | 0.043 ± 0.027 |
| **in scope** | **473** | **0.856 ± 0.018** |
| (unaudited `curtainwall_tzb`, all 854) | | 0.525 ± 0.021 |

Outside FP/100 4.0 ± 1.0 (4.7 on the unaudited set). With the 76 images kept as intact it was 7.5 and intact alarm 0.22, mostly E13 finding the out-of-scope damage. So the old 0.525 was mostly holes and bad outlines: E13 already finds 86% of in-scope panes. The misses are crack (noisy: 40 panes) and partial, not shattered; E14 (S2) should target those. One pane left untagged in review (sheet 48 cell 8, crazed glass round a small hole) was set to `partial`. E7 has no cached tzb maps; it is scored on TIDE (notebook §1b).

**Gate change (in force 2026-11-30).** 473 in-scope panes with a seed SD of 0.018, so §2's target is now `curtainwall_tzb_v2` `pane_recall_inscope`, and its outside FP/100 replaces the unaudited set's as a guard; tzb_v2 crack and partial recall are shown.

### S0 — Gate and housekeeping (code, laptop, ~1 h)

1. `compare_runs.gate`: add the `curtainwall_tzb` target and guard from §2. Keep the table layout; add two columns.
2. Rerun §8 of `tide_v6` for `E13_R1C`/`E13_R2C_1024` seeds 0–1 with `--reuse-cache`. Their pane cache predates the upload of `curtainwall_tzb`, so those seeds have no score on it yet. Do this only if R1C is reconsidered; it does not change the verdicts above.
3. Open the `v6` → `main` pull request; start `v7` from it.

**Gate:** none (code). Tests: the gate passes a run that improves only `curtainwall_tzb`, and rejects one that improves it while `curtainwall_test` falls by more than 1 SD.

### S1 (superseded by §3a) — small broken panes by tiling at a larger window

Distant façades show a broken pane at a few dozen pixels; E13's tiles (1024 → 640 and 640 windows) show `broken_pane` damage at close range. Add a **2048 px window resized to 640** when tiling `broken_pane`, so the same damage also appears 3× smaller, as it does on a distant façade.

- Data: `tile_cubit --src broken_pane --splits train --windows 2048,1024,640 --neg-frac 0.05` into `extras/broken_pane_tiles_ms/`. The tiler already skips windows larger than the photo, so only the 112 photos at 5184×3888 gain the new window.
- Config: `e14_rfdetr_facade_ms.yaml` = `base: e13_rfdetr_facade.yaml`, with `extra_data` pointing at the new folder.
- Check the tile count before training. If the 2048 window more than doubles the façade share of the train list, cap it with `extra_data: subsample`.

**Gate:** §2 vs E13. Expectation: `curtainwall_test` pane recall rises; `curtainwall_tzb` holds.

### S2 — E14: shattered panes pasted into intact curtain-wall façades (next training step)

E13 learned shattered panes from close and mid-range photos (`broken_pane`). Paste shattered-pane crops from `broken_pane` train (masked by their polygons) into **intact** curtain-wall panes of intact façade photos, scaled to 2–10% of the image width. Label them as `broken_glass`.

- Sources of intact façades: the curtain-wall negative tiles already in `extras/hardneg` (`neg_cwall`, from the Brandon-Johns installation dataset), and the high-resolution façade dataset found on 2026-11-29 (PMC12361793; human step: download and check its license).
- Code: one script, `data/paste_panes.py`, writing a YOLO-seg folder that `extra_data` reads as it is. No new training code.
- Never paste from tiaozhanbei or skyvision: both are test sets.

**Gate:** §2 vs E13 (`curtainwall_tzb_v2` in-scope recall up, crack and partial recall the rows to watch; glass recall and façade false alarms held).

### S3 — Intact glass façades as a false-alarm guard (built 2026-11-29; re-score pending)

For commercial use, false alarms on intact reflective façades matter as much as recall. `curtainwall_v2` has only 12 intact images, so its intact alarm moves in steps of about 0.08 and cannot be a guard.

**Built:** `extras/facade_intact/` (empty labels, 441 photos; split by building on 2026-11-30 into 265 `test/` and 176 `train/`, see F2), registered in `PANE_SETS`. Every photo was checked by eye; all verdicts and reasons are in `docs/audit/facade_intact_review.csv`.

- **29** from the photos the user gathered (`raw/wikimedia/intact`, 37 photos). 8 dropped: 2 **damaged** (a storm-hit tower with taped and boarded panes; a broken pane hanging out of its frame), 5 not glass façades, 1 duplicate. No source list was kept for these.
- **412** from Wikimedia Commons (`raw/wikimedia_commons`), found by crawling *Curtain walls*, *Glass facades* (by country, ~40 countries), *Glass skyscrapers*, *Glass curtain walls* and *Reflections in glass facades* two levels deep: 1,077 files → 713 after filters (JPEG, short side ≥ 1,200 px, CC0 / public domain / CC BY / CC BY-SA, no castle/church/ruin/damage/construction/interior/night keywords, not already held) → 434 kept on review → 412 downloaded (22 hit the Commons rate limit and were skipped). The 279 dropped on review: interiors, glass too distant, duplicates and near-duplicates of the same building, construction cranes or lifts at work on a façade, signage, and glass that could pass for damage (crackled art glass, weathered channel glass with rusty frames). Title, page, licence and author of each are in `docs/audit/facade_intact_sources.csv` (CC BY / CC BY-SA need attribution if the set is shared).
- All photos are scaled to a long side of at most 1,920 px (the size Commons serves) so panes appear at a similar scale; long sides range 1,400–1,920 px.

Build: `python -m glass_crack_models.data.facade_intact` → `data/facade_intact.zip` (276 MB).

**Gate:** "FP/100 on `facade_intact` does not rise by more than the reference's SD" is a third FP guard in §2. FP/100 counts every false region; the share of photos with any alarm is shown only.

**Limits:** Commons photos are mostly street-level and European; few are drone-height views of tall towers. Elicc's own inspection photos would be the best addition (same review CSV). Intactness was judged at thumbnail size, so a few small defects may remain; a re-score that flags a photo heavily is worth a look before trusting the FP rate.

### Precision (2026-11-30): P1 measure, P2 thinner masks, F2 façade hard negatives

Two precisions, two causes.

- **Pixel precision on glass close-ups.** E7 is level with GlassCurtainCrackNet (#6) at region level (P 0.907 vs 0.911) but not at pixel level (P 0.767 vs 0.911; R 0.788 vs 0.721). Our masks look wider than the hand-drawn crack lines: precision trades for recall at the pixel level, without extra false regions.
- **False alarms on intact façades.** What matters for Elicc. Measured by S3; not yet known for E13.

**P1 — measure (code done; read in notebook §2).** `image_record` now also counts predicted pixels within `MATCH_DILATE_PX` (3 px) of a GT pixel and the reverse, giving `px_precision_tol`, `px_recall_tol`, `px_f1_tol`; and mean mask width (area / skeleton length) of predictions and labels, `pred_width` and `gt_width`. They are in the paper-style table of `compare_runs`. Tolerant scores are reported next to the strict ones, never instead. **Read:** if `Pixel P ±3 px` is far above `Pixel P` and `Pred width` > `GT width`, the gap is mask edges (P2); if tolerant precision is also low, it is false regions.

**P2 — thinner masks, inference only (code done; notebook §3).** RF-DETR cuts each instance mask at probability 0.5 (logit 0, fixed inside rfdetr 1.12's `PostProcess`). `run_eval --mask-thr p` shifts the logits so the cut is at p (`infer/predictors.rfdetr_mask_threshold`, RF-DETR only). Sweep p ∈ {0.6, 0.7, 0.8} on E13 seed 0 **valid** (pick by valid pixel F1), then run the pick on 3 seeds over every set (`E13_M<p>`). **Adopt** as E13's inference setting if test pixel P rises by more than E13's SD and no gated row falls by more than E13's SD (`broken_glass` masks thin too, so tzb_v2 in-scope recall is the row to watch). Cost: ≈ 1.5 GPU hours.

**Sweep and E13_M70 result.** Valid, E13 seed 0:

| mask_thr | Pixel P | Pixel R | Pixel F1 | Pixel P ±3 px | Region F1 | Pred width | GT width |
|---|---|---|---|---|---|---|---|
| 0.5 (E13) | 0.692 | 0.852 | 0.764 | 0.746 | 0.840 | 16.39 | 13.02 |
| 0.6 | 0.695 | 0.845 | 0.763 | 0.745 | 0.828 | 16.00 | 13.02 |
| 0.7 | 0.688 | 0.835 | 0.754 | 0.734 | 0.820 | 15.57 | 13.02 |
| **0.8** | **0.830** | 0.810 | **0.820** | **0.878** | 0.809 | 13.49 | 13.02 |

The 3-seed run used 0.70, not the valid pick (0.80). E13_M70 is rejected: tzb_v2 in-scope recall +0.017 (within SD), `curtainwall_v2` outside FP/100 +0.9 against SD 0.7, and it was below 0.5 on every pixel column of the sweep.

**P2′ — E13_M80, the valid pick: not adopted (scored 2026-12-01, read 2026-12-07; notebook §3c).** Merged test, 3 seeds: pixel F1 0.762 ± 0.009 vs E13 0.763 ± 0.014. Pixel P 0.754 → 0.782 and pixel R 0.773 → 0.742 cancel; region F1 0.852 → 0.837; masks 11.4 → 10.6 px (GT 10.0). On test E13's masks are only ≈ 1.4 px wider than the labels (≈ 3.4 px on valid), so cutting higher trades recall for precision one for one. The sweep misled because it used seed 0 alone, the seed with the lowest valid pixel F1 (0.764 vs 0.843 / 0.835); 0.80 lowers seed 2's valid pixel F1 (0.835 → 0.757). **P2 closed:** the mask cut is not a pixel-F1 lever for E13. Future sweeps pick on the 3-seed valid mean.

The paper-style table printed empty in notebook §2, §3 and §6 because the `sed` range stopped at the blank line after the heading; fixed with an `awk` extractor.

**F2 — intact façades as hard negatives: E15 (code done; notebook §4).**
- `facade_intact` is now split **by building**: photos are grouped by their Commons title with dates, counters and photo ids removed, and titles that share their first three words or more than half their words are joined (union-find); whole groups go to `train/` with a fixed hash (35%). 441 → **265 test** (242 groups, the gated guard) and **176 train** (134 groups). Over-merging neighbours is the safe direction; a same-building pair the titles miss would leak, and make E15 look better on the test than it is. User-gathered photos have no title and are their own group.
- `extra_data` gains `negatives: true`: a set whose labels are all empty joins train without adding a class (it refuses a labelled image).
- `e15_rfdetr_facade_neg.yaml` = E13 + 250 tiles of `facade_intact/train` (≈ 9% of the train list; E4b's 30% cost YOLO most of its recall).
- **Run only if S3 shows E13 raising false alarms on intact façades** (e.g. intact alarm > 0.3). **Adopt** if `facade_intact` FP/100 falls by more than E13's SD and no gated row gets worse by more than E13's SD. Cost: ≈ 8 GPU hours (3 seeds).

If both P2 and F2 pass, E15 is scored with P2's mask threshold too before it becomes the reference. S4 (a pane classifier on detected crops) stays the fallback for façade false alarms.

### R1′ — E12p: #6's mask head as the paper describes it (2026-11-30; done 2026-12-01: reproduced; fails the gate, stays a literature result)

V6's E12 was a stand-in for #6's head, not a copy. #6 (§2.3, Fig. 5) up-samples the coarse mask 2× bilinearly, then **picks points and re-predicts each one with a small fully connected network**, from the up-sampled mask and backbone features, repeating until the final resolution. That is PointRend (Kirillov et al. 2020). E12 instead runs learned transposed convolutions over the whole mask and never goes back to the backbone. So V6's "E12 = #6 reproduced" overstated it.

- **E12p** (`e12p_maskrcnn_point.yaml`, `mask_head: point_refine`): stock 28×28 coarse head plus a point MLP (3 × 256, coarse class logits fed into every layer) reading FPN P2 at each point.
  - Training: the coarse mask loss plus a point BCE at 196 points per RoI (3× oversampled, 75% most uncertain, 25% uniform; PointRend's Mask R-CNN settings, since #6 gives none), against the full-resolution GT.
  - Inference: 28 → 56 → 112 → 224, re-predicting the 784 most uncertain cells per step.
- **Only the head changes**: R50-FPN v2, 640 px, 26 epochs, as E12a/E12. #6 also used ResNet-101, about 1333 × 800 inputs and about 360 epochs; those are not copied, so E12a / E12 / E12p stay a clean head comparison.
- **Read:** the head counts as reproduced if E12p beats E12a on pixel F1 by more than 1 SD (#6's claim). Also against E12, to see if the faithful head is worth more than the stand-in. Mask R-CNN is not expected to pass the E13 gate (E12 fired everywhere on panes); E12p is a literature check, not a candidate.
- Cost: ≈ 3.5 GPU h (3 seeds; the point head adds a little to E12's ≈ 1 h per run).

**Result (2026-12-01, merged test, frozen threshold, 3 seeds, mean ± SD):**

| | Pixel P | Pixel R | Pixel F1 | Defect IoU | mIoU | Region F1 | Strict P | Strict R |
|---|---|---|---|---|---|---|---|---|
| E12a (stock head) | 0.544 ± 0.173 | 0.640 ± 0.012 | 0.579 ± 0.111 | 0.413 ± 0.108 | 0.703 ± 0.056 | 0.661 ± 0.025 | 0.367 ± 0.030 | 0.478 ± 0.071 |
| E12 (deconvolution stand-in) | 0.663 ± 0.073 | 0.720 ± 0.018 | 0.688 ± 0.039 | 0.526 ± 0.045 | 0.760 ± 0.023 | 0.737 ± 0.025 | 0.500 ± 0.071 | 0.544 ± 0.029 |
| **E12p (point refinement)** | **0.759 ± 0.014** | **0.776 ± 0.015** | **0.767 ± 0.010** | **0.622 ± 0.013** | **0.809 ± 0.006** | **0.804 ± 0.009** | **0.789 ± 0.062** | **0.668 ± 0.026** |
| #6 as reported (own data) | 0.911 | 0.721 | 0.797 | – | 0.787 | – | – | – |
| #6's own Mask R-CNN baseline | 0.724 | 0.577 | 0.642 | – | – | – | – | – |

E12p: pixel P / R at ±3 px 0.859 / 0.857; predicted width 11.0 ± 0.7 px against 10.0 px GT.

- **Reproduced.** E12p beats E12a on pixel F1 by 0.19, well above E12a's SD (0.111). Only the head differs, so #6's claim holds on our data.
- **The faithful head beats the stand-in.** E12p is 0.08 F1 above E12 (≈ 2 SD of E12) and steadier across seeds (F1 SD 0.010, against 0.039 for E12 and 0.111 for E12a). V6's E12 under-sold #6.
- **The gain is mostly precision.** Strict P rises 0.50 → 0.79 and pixel P 0.66 → 0.76 over E12, and the masks are about the GT width (11 vs 10 px). That is the thin-mask problem P2 attacks with a threshold, solved in the head instead.
- **Close to #6.** Pixel F1 is 0.03 below #6's 0.797 and mIoU 0.022 above its 0.787, at R50, 640 px and 26 epochs instead of R101, about 1333 × 800 and about 360 epochs. Different data, so only a rough comparison, but well above #6's own Mask R-CNN baseline (0.642).
- **Gate candidate after the result above:** the pre-registered read called E12p a literature check, not a candidate. The pixel numbers above made it worth gating against E13.

**Gate vs E13 (2026-12-01, 3 seeds each, mean ± SD): rejected, every gated row fails.**

| | E12p | E13 | |
|---|---|---|---|
| `curtainwall_tzb_v2` in-scope recall (target) | 0.280 ± 0.049 | 0.856 ± 0.019 | fail |
| Merged recall @ P ≥ 0.85 (guard ≥ 0.85) | 0.777 ± 0.012 | 0.876 ± 0.011 | fail |
| `curtainwall_v2` outside FP/100 | 81.2 ± 53.2 | 6.8 ± 0.7 | fail |
| `curtainwall_tzb_v2` outside FP/100 | 33.9 ± 22.3 | 3.9 ± 1.0 | fail |
| `facade_intact` outside FP/100 | 2525 ± 1002 | 279 ± 53 | fail |
| `facade_intact` intact alarm (shown) | 0.975 ± 0.025 | 0.699 ± 0.006 | |
| `curtainwall_tzb_v2` crack / partial / shattered / hole recall (shown) | 0.842 / 0.412 / 0.177 / 0.291 | 0.692 / 0.670 / 0.926 / 0.043 | |

- **Better pixels on crack photos, worse on façades.** On the merged test the threshold-free numbers also favour E13 (PR area 0.784 vs 0.883), so E12p's paper-style gain is precision at one threshold on crack close-ups, not a better detector. On façades it fires everywhere, like E12: 9× E13's false alarms on intact façades, and an alarm on 97.5 % of them.
- **Shattered panes are where it fails.** Shattered recall 0.177 against 0.926 on `curtainwall_tzb_v2`. An instance detector has to find a box per crack; a crazed pane is one big texture, not countable instances, and the boxes miss it. Mask R-CNN is the wrong shape of model for the dominant in-scope type (340 of 473 panes).
- **The one thing it does better: individual cracks.** `curtainwall_tzb_v2` crack recall 0.842 ± 0.101 vs 0.692 ± 0.104 (≈ 1.5 SD of E13, on only 40 panes). This is the type E14 targets. Not a reason to adopt E12p; a hint that refining the most uncertain points against fine features helps thin lines, which could be tried on E13's own decoder later (E16 below).
- **Verdict:** E12p reproduces #6's head and stays a literature result. E13 remains the reference. Mask R-CNN is closed for Elicc.

### R2 — E16: point refinement on RF-DETR's mask head (planned 2026-12-04, code done 2026-12-04; only if P2 falls short)

E12p showed what #6's head is good at (pixel precision, masks at GT width, single-crack recall 0.84 vs E13's 0.69) and what Mask R-CNN is bad at (shattered panes, façade false alarms). E16 keeps E13's detector, which handles shattered panes and façades, and swaps in only the refinement idea.

**Why E13's masks are fat (read from rfdetr 1.12.1's source).** RF-DETR-Seg Large runs at 504 px. Each query's mask is a dot product of the query with backbone features up-sampled to a quarter of the input, so 126 × 126 cells (≈ 5 px of a 640 px tile each). Those features come from a ViT with 12 px patches, so a crack a few pixels wide is blurred over several cells before `PostProcess` scales the mask to the tile. rfdetr already trains its mask loss at uncertainty-sampled points (PointRend's sampling), but never re-predicts those points from finer features. That is the missing half of #6's head.

- **What changes** (`train/rfdetr_point.py`): RF-DETR's segmentation head stays and gives each query its coarse 126 × 126 mask. A point refiner adds:
  - a 3-layer conv stem on the input image (stride 2, 64 channels), because the backbone has no fine map;
  - E12p's point MLP (3 × 256, coarse logit fed into every layer), reading the stem features, the image RGB and the query's coarse logit at each point.
  - At inference, 2 rounds of 2× bilinear up-sampling (126 → 252 → 504, the input size), each re-predicting the 4,096 most uncertain cells of every query. `PostProcess` then scales to the tile as before.
  - Detection, matching, the classes and the data stay E13's.
- **Training:** E13's losses unchanged, plus `loss_mask_point_ce` and `loss_mask_point_dice` on the final decoder layer's matched queries. They use the same point count and sampling as rfdetr's own mask loss (3× oversampled, 75 % most uncertain) against full-resolution GT, with rfdetr's mask loss weights (5, 5).
- **Start: COCO, E13's full recipe (50 epochs), not E13's checkpoint.** Only the head differs, as for E12a → E12p, and E16 does not get 70 epochs against E13's 50.
- **Hook:** no rfdetr edits; pinned to rfdetr 1.12.1, whose internals it relies on. `mask_head: point_refine` swaps rfdetr's built `LWDETR` and `SetCriterion` to subclasses while `RFDETR.train` runs, as E12p swaps torchvision's `RoIHeads`. The refiner's weights are saved as `point_refiner.*`. rfdetr's own loader drops them ("loaded only partially" warning, expected), and `RfDetrPredictor` adds them back. E7/E13 checkpoints have none and score as before.
- **Tests** (`glass_crack_models/tests/test_rfdetr_point.py`, CPU, Seg Nano at random init): the new losses reach the refiner and only on the final layer, eval masks come out 4× finer, only uncertain cells change, and checkpoint weights round-trip. Also an end-to-end CPU run: one epoch of `RFDETR.train` (EMA, validation, checkpoints), then `RfDetrPredictor` on the checkpoint. Not yet run on GPU: notebook §6a's smoke run does that.
- **Run only if P2 is not adopted, or is adopted but pixel P stays below 0.85** (E12p 0.76, #6 0.91).
- **Read and adopt (precision step, §2):** adopt if merged pixel F1 rises by more than E13's SD and no gated row falls by more than E13's SD. Shown, not gated: `curtainwall_tzb_v2` crack recall (40 panes, too few to gate; the E12p hint), pixel P ±3 px, predicted mask width.
- **Risk:** finer masks can split a faint broken pane into specks below `MIN_REGION_PX`; tzb_v2 in-scope recall is the row to watch, as in P2. Scoring is slower (4× finer masks for every query).
- Cost: ≈ 8–9 GPU h (3 seeds at about E13's ≈ 2.7 h each, plus the point head) plus scoring.

**General gate vs E13 (3 seeds): rejected**, tzb_v2 in-scope recall −0.021 against SD 0.019 (≈ 1.1 SD); the FP guards and merged R@P≥0.85 hold; tzb_v2 crack recall −0.025, AGDD crack recall +0.138 (shown). 

**Own rule (pixel F1), read 2026-12-07 from `results.csv` (notebook §6c), merged test, 3 seeds:**

| | Pixel P | Pixel R | Pixel F1 | mIoU | Region F1 |
|---|---|---|---|---|---|
| E13 | 0.754 ± 0.005 | 0.773 ± 0.029 | 0.763 ± 0.014 | 0.807 ± 0.009 | 0.852 ± 0.032 |
| E16 | 0.786 ± 0.032 | 0.787 ± 0.004 | 0.787 ± 0.015 | 0.823 ± 0.010 | 0.853 ± 0.026 |
| E15 (no refiner) | 0.782 ± 0.025 | 0.793 ± 0.020 | 0.787 ± 0.015 | 0.823 ± 0.010 | 0.847 ± 0.016 |

- E16 passes its pixel rule (+0.024 against SD 0.014) but still fails tzb_v2 in-scope recall by ≈ 1.1 SD.
- **The gain is not attributable to the refiner yet.** E15 has no refiner and gains exactly as much. The environment is not the cause: TIDE pins (`rfdetr[train]==1.12.1`, torch 2.5.1) are unchanged since V5, and the stock training path of `train_rfdetr.py` is unchanged between E13 and E15/E16. So either two different changes happen to give the same +0.024, or E13's three runs were a low draw (GPU training is not bit-reproducible even at a fixed seed). Next, if pixel F1 matters for the decision: retrain E13 seed 0 once (≈ 2.7 GPU h) to see how far a rerun moves its pixel F1.

### S4 — Two-stage pane-then-crack (only if S2 does not raise `curtainwall_tzb_v2` in-scope recall)

Literature #59 (not #9, whose DOI was not found in V6): detect panes first, then classify or segment each pane crop at full resolution. This needs a pane detector, and our sets label broken panes only, so it is the most expensive step. Plan it only if S2 fails.

### S5 — Crack-specialist routing on cached maps (planned 2026-12-07; code done; notebook §6d)

No model is best at both damage types on `curtainwall_tzb_v2` (3 seeds):

| | crack (40 panes) | shattered (340) | `facade_intact` FP/100 |
|---|---|---|---|
| E15 | 0.567 | 0.892 | 8.1 |
| E7 | 0.900 | 0.105 | 453 |
| E12p (#6's head) | 0.842 | 0.177 | 2,525 |

- **Idea:** keep E15's output as is and let a crack specialist (E7 or E12p, neither has `broken_glass`) add regions. Run both over the whole image and merge, and the specialist's façade false alarms come back, so each specialist region (at its own frozen threshold) is kept only if E15's raw score somewhere inside it reaches a gate g. Kept pixels are lifted to at least E15's threshold; E15's own scores are never lowered, so with no specialist the result is exactly E15.
- **Code:** `eval/route_panes.py` (tests in `tests/test_route_panes.py`). Reads the cached score maps of both runs (seeds paired), no GPU. The pane caches hold one map per model (E15: crack + scratch + `broken_glass`; E7/E12p: crack + scratch), so this is "E15 plus extra crack regions", not a per-class swap.
- **Pre-registered:** primary g = 0.05; g ∈ {0, 0.01, 0.2} shown as sensitivity only (the pane sets are external and never used to pick).
- **Adopt** if tzb_v2 in-scope recall rises by more than E15's SD (0.015) and `facade_intact` FP/100 and both curtain-wall outside FP/100 stay within E15's SD. Shown, not gated: tzb_v2 crack recall (40 panes, about ±0.1), merged-test region and pixel F1.
- **Expected limit:** plan V7 S2 found 72% of E13's missed panes score below 0.05 inside the pane. If E15 behaves alike, g = 0.05 lets few new panes through, and g = 0 brings back the false alarms. The sensitivity rows show where that trade-off lands.
- **Checked locally (2026-12-07):** E7_s0 alone reproduces its `results.csv` row on merged test (region F1 0.861, pixel F1 0.776).
- Cost: ≈ 20 min CPU on TIDE. If it passes, deployment runs two models per image.

## 4. Experiment register

| ID | Change | Seeds | Compared with | Step |
|---|---|---|---|---|
| — | Gate with `curtainwall_tzb` | code | — | S0 |
| — | `curtainwall_test_v2` audit + hole/shattered recall | eval only | — | S1′ |
| — | `facade_intact` test set (441 photos; 265 after the F2 split) | eval only | E7, E13 | S3 |
| E14 | E13 + shattered panes pasted into intact façades | 3 | E13 | S2 |
| — | `curtainwall_tzb_v2`: tzb panes tagged hole / shattered / both, bad outlines removed | eval only | E7, E13 | S1″ |
| — | Pixel tolerance + mask width in the paper-style table | eval only | E7, E13 | P1 |
| `E13_M<p>` | E13 with masks cut at probability p (0.6/0.7/0.8, picked on valid); M70 rejected | 3 (inference) | E13 | P2 |
| `E13_M80` | E13 with masks cut at 0.80, the seed-0 valid pick; test pixel F1 0.762 vs 0.763, not adopted | 3 (inference) | E13 | P2′ |
| E15 | E13 + 250 intact-façade tiles (other buildings) as hard negatives | 3 | E13 | F2 |
| E12p | E12a + #6's point-refinement head (PointRend, 28 → 224); reproduced, pixel F1 0.767 ± 0.010; gate: rejected (tzb_v2 in-scope 0.280 vs 0.856) | 3 | E12a, E12; gate vs E13 | R1′ |
| E16 | E13 recipe + #6's point refinement on RF-DETR's mask head (126 → 504); only if P2 falls short | 3 | E13 | R2 |
| `E15+E7`, `E15+E12p` | E15 plus a crack specialist's regions where E15's score reaches g (cached maps, primary g = 0.05) | 3 (CPU) | E15 | S5 |

**Budget:** S1′ done. S3 built; ≈ 1 h of re-scoring (notebook §2, also gives P1). P2 ≈ 1.5 GPU h. E15 ≈ 8 GPU h, only if S3 shows the need. E12p ≈ 3.5 GPU h. E14 ≈ 1 day of code (paste script), plus ≈ 9 h of GPU (3 runs). E16 (code done) ≈ 8–9 GPU h, only if P2 falls short.

## 5. Carried over, not planned

- Hole-type damage (S2′): deferred, low priority on commercial buildings; still reported per damage type.
- E9 seed 0: E9 fails with or without it (V6 §9); rerun only for a 3-seed table.
- The authors of #6/#7 did not answer the data request (2026-11-29, about two months). Not waiting on it.
- Other public data searched on 2026-11-29: no other curtain-wall crack set. Building-damage sets with a "broken window" class (war and disaster damage) are a possible third test later.

## 6. Out of scope

Training on any tiaozhanbei or skyvision image; the AGDD veto (V6 §9); YOLO/U-Net/Mask R-CNN tracks (frozen as V6 rows); diffusion-generated images; deblurring; SAM/Mamba.
