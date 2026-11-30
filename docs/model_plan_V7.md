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

Same as V6 §9, with the target moved to the set that shows skyscraper-type damage. `curtainwall_v2` is 58% holes (57 of 98 panes), so its recall is shown but does not decide; its false alarms are still guarded:

| Role | Metric | Condition vs the reference |
|---|---|---|
| Target | `curtainwall_tzb` pane recall (854 cracked/shattered panes) | rises by more than the reference's SD |
| Guard | merged test recall @ P≥0.85 | does not fall by more than the reference's SD |
| Guard | outside FP/100 on `curtainwall_v2` and `curtainwall_tzb` | does not rise by more than the reference's SD |
| Guard | FP/100 on `facade_intact` test (265 intact glass façades, S3; split by building, F2) | does not rise by more than the reference's SD |
| Shown | `curtainwall_v2` pane recall (mostly holes), AGDD `images/` crack recall, intact alarm on `curtainwall_v2` (12 images) and `facade_intact` (265 photos) | not gated |

**Precision steps** (P2, F2) only have to hold the target, not raise it. `compare_runs` still prints its usual verdict (which asks for a rise), so for them the rows decide: the precision metric they target improves by more than the reference's SD, and no gated row gets worse by more than the reference's SD.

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

**Gate:** §2 vs E13 (`curtainwall_tzb` pane recall up; glass recall and façade false alarms held).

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

**P2 — thinner masks, inference only (code done; notebook §3).** RF-DETR cuts each instance mask at probability 0.5 (logit 0, fixed inside rfdetr 1.12's `PostProcess`). `run_eval --mask-thr p` shifts the logits so the cut is at p (`infer/predictors.rfdetr_mask_threshold`, RF-DETR only). Sweep p ∈ {0.6, 0.7, 0.8} on E13 seed 0 **valid** (pick by valid pixel F1), then run the pick on 3 seeds over every set (`E13_M<p>`). **Adopt** as E13's inference setting if test pixel P rises by more than E13's SD and no gated row falls by more than E13's SD (`broken_glass` masks thin too, so tzb pane recall is the row to watch). Cost: ≈ 1.5 GPU hours.

**F2 — intact façades as hard negatives: E15 (code done; notebook §4).**
- `facade_intact` is now split **by building**: photos are grouped by their Commons title with dates, counters and photo ids removed, and titles that share their first three words or more than half their words are joined (union-find); whole groups go to `train/` with a fixed hash (35%). 441 → **265 test** (242 groups, the gated guard) and **176 train** (134 groups). Over-merging neighbours is the safe direction; a same-building pair the titles miss would leak, and make E15 look better on the test than it is. User-gathered photos have no title and are their own group.
- `extra_data` gains `negatives: true`: a set whose labels are all empty joins train without adding a class (it refuses a labelled image).
- `e15_rfdetr_facade_neg.yaml` = E13 + 250 tiles of `facade_intact/train` (≈ 9% of the train list; E4b's 30% cost YOLO most of its recall).
- **Run only if S3 shows E13 raising false alarms on intact façades** (e.g. intact alarm > 0.3). **Adopt** if `facade_intact` FP/100 falls by more than E13's SD and no gated row gets worse by more than E13's SD. Cost: ≈ 8 GPU hours (3 seeds).

If both P2 and F2 pass, E15 is scored with P2's mask threshold too before it becomes the reference. S4 (a pane classifier on detected crops) stays the fallback for façade false alarms.

### S4 — Two-stage pane-then-crack (only if S2 does not raise `curtainwall_tzb` pane recall)

Literature #59 (not #9, whose DOI was not found in V6): detect panes first, then classify or segment each pane crop at full resolution. This needs a pane detector, and our sets label broken panes only, so it is the most expensive step. Plan it only if S2 fails.

## 4. Experiment register

| ID | Change | Seeds | Compared with | Step |
|---|---|---|---|---|
| — | Gate with `curtainwall_tzb` | code | — | S0 |
| — | `curtainwall_test_v2` audit + hole/shattered recall | eval only | — | S1′ |
| — | `facade_intact` test set (441 photos; 265 after the F2 split) | eval only | E7, E13 | S3 |
| E14 | E13 + shattered panes pasted into intact façades | 3 | E13 | S2 |
| — | Pixel tolerance + mask width in the paper-style table | eval only | E7, E13 | P1 |
| `E13_M<p>` | E13 with masks cut at probability p (0.6/0.7/0.8, picked on valid) | 3 (inference) | E13 | P2 |
| E15 | E13 + 250 intact-façade tiles (other buildings) as hard negatives | 3 | E13 | F2 |

**Budget:** S1′ done. S3 built; ≈ 1 h of re-scoring (notebook §2, also gives P1). P2 ≈ 1.5 GPU h. E15 ≈ 8 GPU h, only if S3 shows the need. E14 ≈ 1 day of code (paste script), plus ≈ 9 h of GPU (3 runs).

## 5. Carried over, not planned

- Hole-type damage (S2′): deferred, low priority on commercial buildings; still reported per damage type.
- E9 seed 0: E9 fails with or without it (V6 §9); rerun only for a 3-seed table.
- The authors of #6/#7 did not answer the data request (2026-11-29, about two months). Not waiting on it.
- Other public data searched on 2026-11-29: no other curtain-wall crack set. Building-damage sets with a "broken window" class (war and disaster damage) are a possible third test later.

## 6. Out of scope

Training on any tiaozhanbei or skyvision image; the AGDD veto (V6 §9); YOLO/U-Net/Mask R-CNN tracks (frozen as V6 rows); diffusion-generated images; deblurring; SAM/Mamba.
