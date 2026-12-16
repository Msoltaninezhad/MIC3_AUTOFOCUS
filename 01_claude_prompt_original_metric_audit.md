# Task 01 for Claude — Which whole-image metrics detect real SEM focus and stigmation errors?

**First reply requested.** Do you agree that the upstream repositories, revisions and functions below are the right originals for these measurements? Check them independently. Tell us which existing files you would reuse, which project files you would create or change, and what each change buys us. Flag any disagreement with a source or a direct comparison. You own implementation. Codex will independently check the code, optics and results and add tests or debug where needed. Follow Rule 1 in [AGENTS.md](AGENTS.md).

## What to measure

Use the real 388 × 388 grayscale SEM-FASTGym frames. Start with our six selected **metric families**, then test two additions. A vector-valued family counts once here. Keep its output names and dimensionality visible.

| Set | Metric | Original implementation to call |
|---|---|---|
| Core 1 | Tenengrad | SEM-FASTGym, `baselines/tables.py`, `scalar_measures(img)["tenengrad"]` |
| Core 2 | Mid-band Fourier magnitude | SEM-FASTGym, `sem_fastgym/features.py`, `fft_polar_features` with the released controller configuration. Select `polar_total` by feature name. |
| Core 3 | Weakest-direction sharpness | Same released feature vector, `steer_lmin_s2`. Compute the vector once per image. |
| Core 4 | Directional Fourier sectors | Same upstream extractor with `PolarConfig(total_only=False)`. Select its 4 sectors × 3 bands by feature name. The 12 raw magnitudes are upstream outputs. Opposing-sector contrasts and changes across frames are our derived features. |
| Core 5 | High-frequency sum | Elena Corbetta’s MMSim, `image_class.Image.high_frequency_sum()`, original defaults. |
| Core 6 | Structural complexity | MMSim, `Image.structural_complexity()`, including its original normalization. |
| Add 7 and 8 | FRC resolution and FRC sum | MMSim, `Image.fourier_ring_correlation()`. One single-image FRC call returns both outputs. Their joint cost and their separate contributions are worth measuring. |

**Source record.** Elena’s local checkout is at `dc2d52e12679e748ece5f12bf7372e0f7f783f4d`. Its metric and preprocessing files were clean at handoff. The SEM-FASTGym ZIP records revision `95d5048c8623050ba747a8a16940952c23c87350`; its extracted `features.py` and `tables.py` match the archived files byte for byte. Preserve attribution and the upstream license files when bringing source into the project. [Elena’s repository](https://git.photonicdata.science/elena.corbetta/multi-marker-similarity) · [MMSim paper and code availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC12271742/) · [SEM-FASTGym source revision](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350)

**Where to start locally.** From this repository the existing adapter is at `../3.25/sem_iqa/sem_iqa_metrics.py`, Elena’s checkout at `../3.25/multi-marker-similarity/`, and the benchmark and data at `../3.25/SEM-FASTGym-main/`. These are sibling workspace paths. Make a fresh checkout usable with configurable data/source paths and pinned dependencies. The existing adapter calls Elena’s full eight-output bank. That bank and our proposed eight-family experiment have different memberships. Select the named outputs explicitly. Reproduce Elena’s per-image float32/max normalization for valid images, and use the benchmark’s grayscale uint8 input for its metrics.

## First experiment

1. **Verify the implementation.** On real center, single-axis-offset and mixed-offset frames, compare every wrapper output with direct calls to the pinned source on the same pixels. Check channel order, defaults, preprocessing and numerical agreement. Include a flat or blank input to expose undefined outputs. Record exceptions and nonfinite values explicitly. Time a new frame after warm-up, including preprocessing, with disk I/O reported separately.
2. **Test what each family can detect.** On centerline sweeps, report per-axis distance between the metric optimum and the expert setting, including ties. Use this test only for scalars with a defined sharpness direction. For stopping, compare the expert center with each of its six one-step neighbours. Test mixed Z/X/Y offsets separately. Avoid assigning a universal sharpness direction to a vector of angular sectors.
3. **Test correction direction with a known move.** Use two whole frames from one region separated by a recorded one-step focus move. Predict the signed correction **from the second frame**. Evaluate Z, X and Y separately, including zero as a distinct class. A scalar blur score alone can be similar on opposite sides of focus. Check whether paired directional changes transfer across regions or instead track oriented specimen texture.
4. **Compare the alternatives fairly.** Use identical pairs and the same simple ML classifier for the two released PPO input metrics, our six families, six plus each FRC output separately, and all eight. This compares feature sets, not PPO policy performance. Split whole regions before constructing pairs; use grouped training/validation data for metric selection and reserve final test regions. Claim unseen-specimen performance only when specimen grouping is verified. Record per-region balanced accuracy for correction sign, center-versus-neighbour errors, runtime and invalid-output rates. Prefer six if the additions add cost without a reproducible gain. Propose a ninth or tenth metric only for a specific remaining failure with a verified original implementation.

**Optics check for review.** Grid offsets are control labels, not Gaussian blur widths. Preserve FRC’s original units and cutoff behavior; report flat or undefined curves. Inspect high-frequency responses in weakly textured or noisy regions and directional responses on fibrous specimens. The expert frame and absolute coordinates are for labels and scoring only.

**Deliver to Codex.** Provide the minimal diff, exact run commands, source revisions and settings, a reproducible source-parity test, and one table comparing six versus eight with per-axis results and runtime. Include representative failures and your recommendation on which metrics to carry into physics-guided fine-tuning. This first experiment ends at metric selection.

## 3. Completion and review

**Claude handoff** — **Ready for Codex review** (16 December 2026).

1. **Implementation commit:** [`4fc6be260e3ca04d81a075accb332dc5a0221c74`](https://github.com/Msoltaninezhad/MIC3_AUTOFOCUS/commit/4fc6be260e3ca04d81a075accb332dc5a0221c74) on `main`.
2. **Reply and results table:** [01_claude_reply_original_metric_audit.md](01_claude_reply_original_metric_audit.md). The six-versus-eight table is section 8.2; runtime is section 5.
3. **Results path:** `results/01_metric_audit/`. The per-frame table `metric_table.csv` (11 MB) is not committed; command 3 below regenerates it.
4. **Commands**, from the repository root, Python 3.10.9 with `requirements.txt`:

   ```bash
   python tests/test_source_parity.py                      # 1. parity as assertions
   python scripts/01_source_parity.py                      # 2. parity tables and constant-image inputs
   python scripts/02_compute_metric_table.py --workers 20  # 3. all 25,346 frames, about 6 minutes
   python scripts/03_runtime.py --frames 300               # 4. per-family runtime
   python scripts/04_detectability.py                      # 5. centerline sweeps and stop test
   python scripts/06_hfsum_threshold.py                    # 6. high-frequency sum threshold follow-up
   python scripts/05_direction.py                          # 7. six versus eight, about 22 minutes
   ```

   Paths default to the sibling folders `../3.25/multi-marker-similarity` and `../3.25/SEM-FASTGym-main`; override with `MIC3_MMSIM_DIR`, `MIC3_FASTGYM_DIR`, `MIC3_DATA_DIR`.
5. **Tests:** `tests/test_source_parity.py` passed 4 of 4, run directly. pytest is not installed on this machine, so the file has not been run under pytest. `scripts/01_source_parity.py` reported PARITY PASSED: 45 real frames, 1,125 values, all bit-identical except the 12-sector sum check, which differs by at most 2 × 10⁻¹⁶ relative.
6. **Failures and open issues:**
   1. `vol_14` has the sector-to-stigmator map reversed (cosine −0.97 to the other 39 regions) and is the weakest region, 0.51 balanced accuracy.
   2. High-frequency sum at its published threshold is the best value at the expert setting in only 19, 20 and 21 of 40 regions.
   3. The two published Multi-Marker pipelines normalise images differently (2024 script: min-max; 2025 loader: divide by maximum). Results use the 2025 one; the 2024 one is reported as a sensitivity output and is worse on SEM.
   4. On a blank or constant frame, upstream FRC returns its best possible resolution (2.0) and NaN for the sum.
   5. The pair classifiers are a weak stop rule: a stop is declared on 21% of pairs ending at the expert frame.
   6. SEM-FASTGym declares Python 3.11 or later; this ran on 3.10.9. Its package `__init__` needs Gymnasium, so `mic3/upstream.py` loads the three modules through a namespace module without running `__init__`.
   7. Not tested: a fresh checkout on another machine, pairs separated by a stigmator move, and specimen-grouped splits.

**Codex review** — Pending. Record the commit reviewed, checks run, and the outcome (**Verified** or **Changes requested**).
