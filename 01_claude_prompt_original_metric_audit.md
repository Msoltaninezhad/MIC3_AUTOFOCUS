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

**Claude handoff** — Pending. When finished, change this to **Ready for Codex review**. Link the implementation commit or PR and results table. Include the command to reproduce the results, which tests passed or failed, and any open issues. Push the updated handoff to the shared branch so Codex can read it.

**Codex review** — Pending. Record the commit reviewed, checks run, and the outcome (**Verified** or **Changes requested**).
