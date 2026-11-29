# Glass Crack Segmentation — Model Plan V7: Find the Small Broken Panes

**Date:** 2026-11-29 · **Branch:** `v7` (from `v6`) · **Compute:** SDSU TIDE, 1× L40, 12 h sessions
**Supersedes:** `docs/model_plan_V6.md` where they conflict; the V6 §9 adoption rule otherwise stays in force.
**Rules:** DRY, KISS, YAGNI. Each step is gated against the current reference; nothing stacks until it passes.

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

**The problem V7 has to solve: E13 finds half the broken panes in `curtainwall_tzb`, but only 11% in `curtainwall_test`.** The draft of this plan blamed small, distant panes. The S1 check on 2026-11-29 (§3a) showed that was wrong.

Magnified inference does not fix this (2026-11-29, `--gate E13`):

| Mode | Δ `curtainwall_test` pane recall | Δ merged R@P≥0.85 | Δ outside FP/100 | Verdict |
|---|---|---|---|---|
| R1C: 640 px tiles over the image upscaled to 1280 | +0.018 (SD 0.014) ✓ | −0.030 ✗ | +1.7 ✗ | reject |
| R2C_1024: whole image at 1024 px | +0.009 ✗ | +0.006 ✓ | +0.4 ✓ | reject |

R1C's small curtain-wall gain, plus its AGDD recovery (+0.218), shows that scale matters. Changing it only at inference time costs precision on glass, so V7 changes scale during **training**.

## 2. Adoption rule from V7 on (`compare_runs --gate E13`)

Same as V6 §9, with `curtainwall_tzb` added as a second target, so a change must not trade one kind of curtain-wall damage for the other:

| Role | Metric | Condition vs the reference |
|---|---|---|
| Target | pane recall on `curtainwall_v2` (the audited `curtainwall_test`, S1′) **or** `curtainwall_tzb` | at least one rises by more than the reference's SD, and neither falls by more than it |
| Guard | merged test recall @ P≥0.85 | does not fall by more than the reference's SD |
| Guard | outside FP/100 on `curtainwall_v2` and `curtainwall_tzb` | does not rise by more than the reference's SD |
| Shown | AGDD `images/` crack recall, `curtainwall_test` intact alarm (10 images) | not gated |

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

### S2′ — E14: hole-type damage in training

Only after S1′. Sources that are not test sets: hole-type panes already in `broken_pane` train (count them in S1′), and the S2 paste script below with dark-void crops instead of shattered ones.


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

### S2 (kept for S2′) — synthetic broken panes pasted into intact façades

If S1 does not pass, or passes with `curtainwall_test` still below 0.2: paste shattered-pane crops from `broken_pane` train (masked by their polygons) into **intact** curtain-wall panes of intact façade photos, scaled to 2–10% of the image width. Label them as `broken_glass`.

- Sources of intact façades: the curtain-wall negative tiles already in `extras/hardneg` (`neg_cwall`, from the Brandon-Johns installation dataset), and the high-resolution façade dataset found on 2026-11-29 (PMC12361793; human step: download and check its license).
- Code: one script, `data/paste_panes.py`, writing a YOLO-seg folder that `extra_data` reads as it is. No new training code.
- Never paste from tiaozhanbei or skyvision: both are test sets.

**Gate:** §2 vs E13.

### S3 — Intact façades for a real false-alarm guard (human step + eval only)

`curtainwall_test` has 10 intact images, so the intact alarm moves in steps of 0.1 and cannot be a guard. Build `extras/facade_intact/` (test only) from a few hundred intact curtain-wall photos: own photos, or a subset of the high-resolution façade dataset that S2 does not use. Register it as a pane set with empty labels; `run_eval` then reports its intact alarm with no code change.

When it exists, add "intact alarm on `facade_intact` does not rise by more than the reference's SD" as a third guard in §2.

### S4 — Two-stage pane-then-crack (only if S1–S2 leave `curtainwall_test` below 0.2)

Literature #59 (not #9, whose DOI was not found in V6): detect panes first, then classify or segment each pane crop at full resolution. This needs a pane detector, and our sets label broken panes only, so it is the most expensive step. Plan it only if the cheaper scale fixes fail.

## 4. Experiment register

| ID | Change | Seeds | Compared with | Step |
|---|---|---|---|---|
| — | Gate with `curtainwall_tzb` | code | — | S0 |
| — | `curtainwall_test_v2` audit + hole/shattered recall | eval only | — | S1′ |
| E14 | E13 + hole-type damage (existing or pasted) | 3 | E13 | S2′ |
| — | `facade_intact` test set | eval only | — | S3 |

**Budget:** S1′ ≈ half a day of labelling on the laptop, plus CPU re-scoring. E14 ≈ 9 h of GPU (3 runs), plus ≈ 1 day of code if it needs pasted panes. Re-scoring for S3 ≈ 1 h.

## 5. Carried over, not planned

- E9 seed 0: E9 fails with or without it (V6 §9); rerun only for a 3-seed table.
- The authors of #6/#7 did not answer the data request (2026-11-29, about two months). Not waiting on it.
- Other public data searched on 2026-11-29: no other curtain-wall crack set. Building-damage sets with a "broken window" class (war and disaster damage) are a possible third test later.

## 6. Out of scope

Training on any tiaozhanbei or skyvision image; the AGDD veto (V6 §9); YOLO/U-Net/Mask R-CNN tracks (frozen as V6 rows); diffusion-generated images; deblurring; SAM/Mamba.
