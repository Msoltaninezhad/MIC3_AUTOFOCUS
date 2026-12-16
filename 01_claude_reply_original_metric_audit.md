# Task 01 reply from Claude — original metric audit and six-versus-eight test

Date: 16 December 2026. Reply to [01_claude_prompt_original_metric_audit.md](01_claude_prompt_original_metric_audit.md), following [AGENTS.md](AGENTS.md). Sections and table rows are numbered for citing. Everything in sections 4–10 was run on this machine; nothing is committed or pushed yet.

## 1. Summary

1. **I agree with the listed originals**, with one flag: the two published Multi-Marker pipelines normalise images differently, and that changes the high-frequency sum and structural complexity (2.3).
2. **The adapter is bit-identical to the authors' code**: 45 real frames, 1,125 compared values, no mismatch (section 4).
3. **Six is enough. The two FRC outputs add nothing measurable** to correction-direction accuracy on held-out regions (difference from six between −0.001 and +0.000, intervals spanning zero, three seeds) and almost triple the cost per frame (40 ms to 110 ms).
4. **The directional sectors carry the direction.** Six families reach 0.71 balanced accuracy against 0.49 for the two released PPO inputs. Without the sectors, stigmator accuracy falls to about 0.41, near the 0.33 of chance.
5. **For stopping, the authors' own two scalars are the best.** Weakest-direction sharpness beats all six one-step neighbours of the expert frame in 39 of 40 regions.
6. **The high-frequency sum at its published threshold is weak on SEM** (best at the expert setting in 19, 20 and 21 of 40 regions). The same upstream function with a lower threshold reaches 36, 35 and 35.
7. **Recommendation for physics-guided fine-tuning:** carry the sectors and weakest-direction sharpness as the teaching targets, keep mid-band Fourier and Tenengrad as stop and sanity scalars, and drop FRC.

## 2. Are these the correct original implementations?

### 2.1 Verified source record

| # | Item | Checked | Result |
|---|---|---|---|
| 2.1.1 | MMSim checkout revision | `git rev-parse HEAD`, `git status` | `dc2d52e12679e748ece5f12bf7372e0f7f783f4d`, clean |
| 2.1.2 | SEM-FASTGym revision | ZIP archive comment | `95d5048c8623050ba747a8a16940952c23c87350` |
| 2.1.3 | SEM-FASTGym extracted files | SHA-256 of `features.py`, `tables.py`, `dataset.py`, `bench.py` against the ZIP | Identical |
| 2.1.4 | 2024 MM-IQA repository, cloned for comparison | `multi-marker-iqa` at `e0b68e9dcb0ff690c8a568b126e2bec53e79df33` | Function bodies compared with MMSim (2.3) |

### 2.2 Per metric

| # | Family | Callable in the prompt | Agree? | Note |
|---|---|---|---|---|
| 2.2.1 | Tenengrad | `baselines/tables.py`, `scalar_measures(img)["tenengrad"]` | Yes | The call computes six scores at once, so its runtime is the whole call, not Tenengrad alone |
| 2.2.2 | Mid-band Fourier | `fft_polar_features`, released configuration, `polar_total` | Yes | — |
| 2.2.3 | Weakest-direction sharpness | Same vector, `steer_lmin_s2` | Yes | — |
| 2.2.4 | Directional sectors | `PolarConfig(total_only=False)`, 4 sectors × 3 bands | Yes | This one call also returns `steer_lmin_s2` and `polar_total`. Both are bit-identical to the released-controller call, so families 2, 3 and 4 need one call per image |
| 2.2.5 | High-frequency sum | `Image.high_frequency_sum()`, defaults | Yes | See 2.3 |
| 2.2.6 | Structural complexity | `Image.structural_complexity()` | Yes | See 2.3 |
| 2.2.7 | FRC resolution and sum | `Image.fourier_ring_correlation()` | Yes | The class default smooths over 13 samples; the underlying function defaults to 7. The 2024 script also passes 13, so 13 is the published setting |

### 2.3 The one disagreement between sources

The 2024 MM-IQA script (`01_quality-metrics.py`) rescales each image to its own minimum and maximum (`img_norm = 'rescale01'`) before computing metrics. The MMSim loader (`functions_mmsim.load_images`) divides by the maximum only. The metric functions themselves are the same in both repositories: `high_frequency_sum`, `structural_complexity`, `power_spectrum2D`, `FRC` and `FRC_fmax` have identical bodies, and `resolution_FRC_single_image` differs only for non-square images.

I followed the prompt and used the MMSim normalisation. I also computed both affected metrics under the 2024 normalisation as a labelled sensitivity output. On SEM frames the choice matters:

| # | Metric | Expert setting is the unique best along focus / X / Y (of 40 regions) | Stop test, one axis (of 240) |
|---|---|---|---|
| 2.3.1 | High-frequency sum, MMSim normalisation | 19 / 20 / 21 | 190 |
| 2.3.2 | High-frequency sum, 2024 normalisation | 3 / 5 / 8 | 121 |
| 2.3.3 | Structural complexity, MMSim normalisation | 34 / 35 / 35 | 229 |
| 2.3.4 | Structural complexity, 2024 normalisation | 20 / 25 / 24 | 194 |

So the MMSim normalisation is the better of the two published choices for SEM, and the report should name which one is used.

## 3. Files: reuse, add, change

| # | File | Action | Why |
|---|---|---|---|
| 3.1 | `../3.25/multi-marker-similarity/`, `../3.25/SEM-FASTGym-main/` | Reuse untouched | Upstream stays intact (AGENTS rule 1). Nothing is copied into this repository, so GPL and MIT code are not mixed |
| 3.2 | `../3.25/sem_iqa/sem_iqa_metrics.py` | Superseded, not reused | It calls Elena's full eight-output bank, whose membership differs from our families, and it pays for FRC on every frame |
| 3.3 | `mic3/upstream.py` | Added | Finds the two checkouts by environment variable or sibling path, checks SHA-256 of every file we call against the pinned revision, then imports them unmodified |
| 3.4 | `mic3/metrics.py` | Added | Named outputs per family; reproduces each pipeline's input preparation; contains no metric algorithm |
| 3.5 | `mic3/data.py`, `mic3/parity.py` | Added | Dataset labels and folds; the parity checks |
| 3.6 | `scripts/01`–`06` | Added | One script per step; commands in section 11 |
| 3.7 | `tests/test_source_parity.py` | Added | Four tests, runnable with pytest or directly |
| 3.8 | `requirements.txt`, `.gitignore` | Added | Pinned versions; keeps the 8 MB metric table out of git |

Two implementation choices Codex should check:

1. **Importing SEM-FASTGym without Gymnasium.** `sem_fastgym/__init__.py` imports the Gym environment, and Gymnasium is not installed. `upstream.load_fastgym()` registers an empty namespace module named `sem_fastgym` so that `sem_fastgym.features`, `sem_fastgym.dataset` and `baselines.tables` load from the upstream files without running `__init__`. The upstream files run as they are.
2. **Python version.** SEM-FASTGym declares Python 3.11 or later. The three modules used here ran on 3.10.9 with identical outputs across routes, but that is outside the declared range.

## 4. Source parity

`python scripts/01_source_parity.py`, also `python tests/test_source_parity.py` (4 of 4 pass).

Frames: three regions, one per grid size (`vol_01`, `vol_16`, `vol_14`), each at the centre, nine single-axis offsets and five mixed offsets, 45 real frames in total.

| # | Check | Compared against | Values | Bit-identical |
|---|---|---|---|---|
| 4.1 | Decoding | Pillow and OpenCV unchanged-flag decode against the benchmark loader | 135 | 135 |
| 4.2 | Tenengrad | Direct `scalar_measures` call | 45 | 45 |
| 4.3 | Released controller pair | `extract_observation` (the documented entry point) | 90 | 90 |
| 4.4 | 12 sector magnitudes | Direct `fft_polar_features` call, selected by name | 540 | 540 |
| 4.5 | Sum of the 12 sectors equals `polar_total` | Internal consistency | 45 | 38; the rest differ by at most 2 × 10⁻¹⁶ relative (summation order) |
| 4.6 | MMSim input preparation | Elena's own `load_images` reading the same pixels from a TIFF | 45 | 45 |
| 4.7 | High-frequency sum, structural complexity, FRC resolution, FRC sum | Elena's `compute_no_reference_metrics` on her loaded image | 180 | 180 |
| 4.8 | Upstream exceptions | — | 45 | none raised |

## 5. Runtime

`python scripts/03_runtime.py --frames 300`. One Python process, 300 real frames after 10 warm-up frames, Ryzen 9 7900X, OpenCV using its default 24 threads. Each row includes the input preparation that call needs.

| # | Step | Median (ms) | 95th percentile (ms) |
|---|---|---|---|
| 5.1 | Disk read and PNG decode (reported separately) | 5.6 | 8.3 |
| 5.2 | Tenengrad (whole `scalar_measures` call) | 15.0 | 20.0 |
| 5.3 | One polar call: weakest-direction sharpness, 12 sectors, mid-band total | 13.1 | 17.0 |
| 5.4 | High-frequency sum | 10.4 | 12.8 |
| 5.5 | Structural complexity | 1.1 | 1.5 |
| 5.6 | FRC, one call for both outputs | 70.1 | 81.6 |
| 5.7 | **Released PPO pair** | **13.0** | 16.5 |
| 5.8 | **Six families** | **39.8** | 50.1 |
| 5.9 | **Eight families** | **110.1** | 127.7 |

The two FRC outputs come from one call, so they cannot be costed separately; adding either one adds the full 70 ms. Computing all outputs for all 25,346 frames took 367 s with 20 worker processes.

## 6. Invalid outputs

1. **Real frames:** no non-finite value, no non-positive value and no upstream exception in 25,346 frames. No frame had an FRC curve that failed to drop below the 1/7 threshold.
2. **All-zero frame:** high-frequency sum, structural complexity and FRC sum are NaN, because the MMSim normalisation divides by a zero maximum. The benchmark metrics return 0.
3. **Constant frame (128 or 255):** FRC sum is NaN. Mid-band Fourier is not zero (about 17,000 and 33,000) because the Hann window turns a constant into a low-frequency bump; real frames are about a thousand times larger.
4. **A failure to flag:** on any frame with an undefined FRC curve, upstream reports FRC resolution 2.0, which is its best possible value, and prints a console warning. A blank image would therefore rank as the sharpest. The adapter silences the print and passes the value through; `metrics.FRC_NO_CUTOFF` names it so callers can test for it.

## 7. What each scalar can detect

`python scripts/04_detectability.py`. No model is trained, so all 40 regions are used. Sharpness direction was declared in the script before running: larger is sharper for all except FRC resolution. The 12 sector magnitudes have no universal direction and are excluded here.

### 7.1 Centerline sweeps

Number of regions, of 40, whose best value is uniquely at the expert setting, with the other two controls at the expert setting.

| # | Metric | Focus | Stigmator X | Stigmator Y | Mean distance of the best value (grid steps) |
|---|---|---|---|---|---|
| 7.1.1 | Weakest-direction sharpness | 40 | 39 | 40 | 0.01 |
| 7.1.2 | Mid-band Fourier | 40 | 39 | 38 | 0.03 |
| 7.1.3 | Tenengrad | 38 | 38 | 37 | 0.12 |
| 7.1.4 | Structural complexity | 34 | 35 | 35 | 0.37 |
| 7.1.5 | FRC sum | 34 | 33 | 31 | 0.21 |
| 7.1.6 | FRC resolution | 34 | 30 | 27 | 0.27 |
| 7.1.7 | High-frequency sum | 19 | 20 | 21 | 1.72 |

Rows 7.1.3 and 7.1.4 reproduce exactly the counts in Report 02 (38, 38, 37 and 34, 35, 35), which were computed independently. FRC resolution had ties on 14 of the 120 lines, because it takes only a few distinct values; no other metric had ties.

### 7.2 Stop test

Is the expert frame strictly better than a neighbour one step away?

| # | Metric | One axis (of 240) | Two axes (of 480) | Three axes (of 320) | Regions where it beats all six one-axis neighbours (of 40) |
|---|---|---|---|---|---|
| 7.2.1 | Weakest-direction sharpness | 239 | 480 | 320 | 39 |
| 7.2.2 | Mid-band Fourier | 235 | 479 | 319 | 38 |
| 7.2.3 | Tenengrad | 231 | 464 | 309 | 36 |
| 7.2.4 | Structural complexity | 229 | 475 | 319 | 34 |
| 7.2.5 | FRC sum | 207 | 439 | 300 | 30 |
| 7.2.6 | FRC resolution | 200 (15 ties) | 441 | 305 | 26 |
| 7.2.7 | High-frequency sum | 190 | 376 | 248 | 24 |

### 7.3 The high-frequency sum failure, followed up

`python scripts/06_hfsum_threshold.py`. Same upstream function, `threshold` argument varied. Only the first row is the published setting; the others are a project adaptation and are labelled as such.

| # | Threshold (radius in the 388-pixel spectrum) | Focus | X | Y | Stop test, one axis (of 240) |
|---|---|---|---|---|---|
| 7.3.1 | 3/8, the default (146) | 19 | 20 | 21 | 190 |
| 7.3.2 | 97 | 25 | 28 | 28 | 209 |
| 7.3.3 | 63 | 30 | 32 | 32 | 226 |
| 7.3.4 | 29 | 36 | 35 | 35 | 231 |

The default threshold sits above the band where these SEM frames carry specimen detail, so at its default the metric mostly measures the noise share. Even at radius 29 it does not beat rows 7.1.1 to 7.1.3, so I do not propose it as a ninth metric.

## 8. Correction direction from two frames one focus step apart

`python scripts/05_direction.py` (1,336 s).

### 8.1 Protocol

1. **Pairs.** 44,884 ordered pairs (A, B) from one region with B one focus step from A. The target is the sign of the correction from B on each axis, with zero as its own class. Class shares: zero is 13% on focus and 11% on each stigmator.
2. **Features per pair.** For every per-image feature: its value at B, and its change from A to B multiplied by the move sign. The move sign itself is also given. Upstream magnitudes enter as logarithms; FRC outputs enter raw. Six sector contrasts (0° against 90° and 45° against 135°, per band) are added to the sector family and are **our derived features**, not upstream outputs.
3. **Split.** The five supplied folds, whole regions, split before any pair is built. Metric selection uses grouped 4-fold cross-validation inside the 32 training regions. The 8 held-out regions are scored once.
4. **Classifier.** The same for every feature set: one random forest per axis (200 trees, minimum leaf 3, balanced class weights). Linear discriminant analysis as a sensitivity check.
5. **Score.** Balanced accuracy per region, then averaged over the 40 regions. Chance is 0.333.
6. **Scope.** This compares feature sets, not controllers. Specimen grouping is unverified, so the claim is for held-out regions.

### 8.2 Six versus eight

| # | Feature set | Features per image | Validation, mean | Test: focus | Test: X | Test: Y | Test: mean | Cost per frame (ms) |
|---|---|---|---|---|---|---|---|---|
| 8.2.1 | Two released PPO inputs | 2 | 0.487 | 0.697 | 0.379 | 0.380 | 0.485 | 13 |
| 8.2.2 | **Six families** | 23 | 0.705 | 0.799 | 0.671 | 0.670 | **0.713** | **40** |
| 8.2.3 | Six + FRC resolution | 24 | 0.705 | 0.799 | 0.668 | 0.671 | 0.713 | 110 |
| 8.2.4 | Six + FRC sum | 24 | 0.704 | 0.797 | 0.672 | 0.669 | 0.713 | 110 |
| 8.2.5 | Eight families | 25 | 0.705 | 0.799 | 0.669 | 0.669 | 0.712 | 110 |

Paired difference from six, per region, mean over the three axes, with a bootstrap 95% interval over regions:

| # | Feature set | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| 8.2.6 | Two PPO inputs | −0.228 (−0.256 to −0.200) | −0.227 (−0.255 to −0.199) | −0.228 (−0.256 to −0.199) |
| 8.2.7 | Six + FRC resolution | −0.001 (−0.003 to +0.001) | −0.000 (−0.002 to +0.002) | −0.000 (−0.002 to +0.002) |
| 8.2.8 | Six + FRC sum | −0.001 (−0.002 to +0.001) | +0.000 (−0.001 to +0.002) | +0.000 (−0.002 to +0.002) |
| 8.2.9 | Eight | −0.001 (−0.004 to +0.001) | −0.001 (−0.003 to +0.002) | −0.000 (−0.002 to +0.002) |

Six beat the two PPO inputs in 39 of 40 regions. Neither FRC output gives a reproducible gain, alone or together. Validation and test agree.

### 8.3 Where the six gain comes from

Share of non-zero corrections predicted with the **opposite** sign, held-out regions:

| # | Feature set | Focus | Stigmator X | Stigmator Y |
|---|---|---|---|---|
| 8.3.1 | Two PPO inputs | 0.081 | 0.443 | 0.443 |
| 8.3.2 | Six families | 0.049 | 0.088 | 0.094 |

Ablations, held-out regions, balanced accuracy:

| # | Feature set | Focus | X | Y | Mean |
|---|---|---|---|---|---|
| 8.3.3 | Sectors only | 0.794 | 0.665 | 0.666 | 0.708 |
| 8.3.4 | Six without sectors | 0.767 | 0.421 | 0.404 | 0.531 |
| 8.3.5 | Six without weakest-direction sharpness | 0.786 | 0.669 | 0.670 | 0.708 |
| 8.3.6 | Six without high-frequency sum | 0.796 | 0.668 | 0.669 | 0.711 |
| 8.3.7 | Six without structural complexity | 0.799 | 0.669 | 0.669 | 0.712 |
| 8.3.8 | Six without Tenengrad | 0.798 | 0.668 | 0.672 | 0.712 |
| 8.3.9 | Six without mid-band Fourier | 0.798 | 0.670 | 0.673 | 0.714 |
| 8.3.10 | Any single scalar family alone | 0.40 to 0.63 | 0.35 to 0.38 | 0.34 to 0.37 | 0.36 to 0.46 |

The sector family alone gives nearly all of the six-family result. Direction-blind scalars, in any combination, cannot tell the stigmator sign from a focus-step pair. For this task the high-frequency sum, structural complexity, Tenengrad and mid-band Fourier are each removable at no measurable cost.

### 8.4 Stopping from the pair classifiers

A stop is declared when all three axis classifiers predict zero. Held-out regions, six families: stop declared on 21% of pairs ending at the expert frame (80 pairs), on 3.1% of pairs ending one step away (480 pairs), and on 0.2% of pairs farther away. This is a weak stop rule: zero-class recall is 0.56 on focus and 0.28 on each stigmator. The scalar comparisons of section 7.2 are a much stronger stop signal.

### 8.5 Sensitivity to the classifier

Linear discriminant analysis gives lower accuracy and the same ordering: two PPO inputs 0.434, six 0.560, eight 0.563. The gain of eight over six is 0.003.

## 9. Do the directional changes transfer across regions, or track specimen texture?

For each region I fitted a linear map from the two stigmator offsets to the change in the two sector contrasts after one focus step.

1. **The map is the same in 39 of 40 regions.** The cosine between a region's map and the mean map of the other 39 has median 0.94 and is above 0.5 in 39 regions.
2. **The map has the form simple optics predicts.** On average, stigmator X moves the 0°/90° contrast (+0.049 per step) and stigmator Y moves the 45°/135° contrast (−0.048 per step); the cross terms are about 0.003 and 0.006.
3. **It does not track specimen texture.** The contrast change at zero stigmator error is uncorrelated with the specimen's own contrast in the expert frame (r = +0.06 and −0.02). Its size has a median of 0.44 of one stigmator step and exceeds one step in 5 regions.
4. **It is noisy.** The stigmator offsets explain a median of 26% and 28% of the variance of the contrast change.
5. **One region is reversed.** `vol_14` has cosine −0.97: the same change in contrast means the opposite stigmator correction there.

## 10. Representative failures

| # | Failure | Where | Consequence |
|---|---|---|---|
| 10.1 | Reversed direction map | `vol_14` (the 11-step grid acquired 2026-08-24) | Lowest region score: 0.51 mean, 0.39 on focus. A model trained on the other regions corrects stigmation the wrong way here |
| 10.2 | Weak regions | `vol_21`, `vol_17`, `vol_13`, `vol_16`, `vol_22` (0.51 to 0.58) | Five of the six weakest regions have the smallest control step, 15 units, so one grid step changes the image less |
| 10.3 | Spread between regions | All | Per-region accuracy ranges from 0.51 to 0.92; standard deviation 0.15 on focus and 0.11 on each stigmator |
| 10.4 | Weakest-direction sharpness | `vol_35`, stigmator X, off by one step | Its only centerline miss |
| 10.5 | Tenengrad | `vol_13` on all three axes and `vol_12` on focus, off by three steps | Large misses, not near-misses |
| 10.6 | Structural complexity | `vol_16`, `vol_17`, `vol_30`, off by three or four steps on all axes | Fails completely in some regions while fine in most |
| 10.7 | FRC resolution | 14 of 120 centerline sweeps tied | Too coarse to rank neighbouring settings |
| 10.8 | FRC on an undefined curve | Blank or constant frames | Reports its best value (section 6, item 4) |

## 11. Recommendation

1. **Prefer six.** FRC adds 70 ms per frame and no reproducible gain (8.2), is the weakest of the valid scalars for stopping (7.2), and has a silent failure on blank frames.
2. **Carry into physics-guided fine-tuning:** the 12 sector magnitudes with their contrasts and their change across a focus step, and weakest-direction sharpness. These two families do the work in sections 7 and 8.
3. **Keep as cheap scalars for stopping and sanity checks:** mid-band Fourier and Tenengrad. They come from calls already being made or cost 15 ms.
4. **High-frequency sum and structural complexity:** keep them in the report as the Multi-Marker transfer result, with the normalisation stated. On this evidence they do not earn a place as teaching targets. If the high-frequency sum is kept, use a lower threshold and label it as an adaptation (7.3).
5. **No ninth metric.** The remaining failures are a reversed region and small-step regions, which a new scalar would not fix. They point to a calibration step per region or session, which is a controller question for the next task.
6. **For the controller:** direction should come from the paired sector changes, and stopping from scalar comparisons, not from the direction classifier's zero class (8.4).

## 12. Run commands and settings

```bash
# from the repository root; Python 3.10.9, packages as in requirements.txt
python scripts/01_source_parity.py          # section 4 and 6
python tests/test_source_parity.py          # same checks as assertions
python scripts/03_runtime.py --frames 300   # section 5
python scripts/02_compute_metric_table.py --workers 20   # 25,346 frames, about 6 minutes
python scripts/04_detectability.py          # section 7.1, 7.2
python scripts/06_hfsum_threshold.py        # section 7.3
python scripts/05_direction.py              # sections 8 and 9, about 22 minutes
```

1. **Paths.** Defaults are the sibling folders `../3.25/multi-marker-similarity` and `../3.25/SEM-FASTGym-main`. Override with `MIC3_MMSIM_DIR`, `MIC3_FASTGYM_DIR` and `MIC3_DATA_DIR`.
2. **Pinned revisions and file hashes** are in `mic3/upstream.py`; a mismatch stops the run.
3. **Outputs** are in `results/01_metric_audit/`: `parity.csv`, `flat_inputs.csv`, `runtime.csv`, `centerline_*.csv`, `stop_test_*.csv`, `hfsum_threshold.csv`, `direction_*.csv`, `sector_transfer_per_region.csv`, `direction_log.txt`.
4. **Random seeds.** Forest seeds 0, 1 and 2; bootstrap seed 0; runtime frame sample seed 0.

## 13. Limits, and what I would ask Codex to check

1. **Regions, not specimens.** The folds hold out regions. The dataset does not map regions to its 10 specimens, so nothing here supports a claim about unseen specimens.
2. **Focus-step pairs only.** Section 8 uses pairs separated by a focus move. Pairs separated by a stigmator move were not tested.
3. **Recorded grid only.** No synthetic boundary frames were used. Pairs exist only where both frames are recorded.
4. **Runtime depends on threading.** Timings are single-process with OpenCV's default threads; inside the 20-worker run OpenCV was set to one thread per worker.
5. **Grid steps are control labels.** A step is a different physical change in different regions (10.2), so accuracies are per grid step, not per unit of blur.
6. **Please check:** the namespace-module import in `upstream.load_fastgym()`; that taking logarithms and building sector contrasts is a fair treatment for every feature set; the leakage argument in 8.1 item 3; and the optical reading of section 9, in particular what would make one region's map reverse.
