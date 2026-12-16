# Report 16 CNN training · Five held-out folds and three seeds

**The extra focus view helped distinguish near misses, particularly on Z.** On held-out regions, the pair falsely said STOP in 56.0% of observations one step away. The triplet did so in 32.2%. It also recognized fewer true targets, 83.3% versus 89.2%. These are decisions on supplied images. Neither an episode success rate nor an acquisition-budget win follows from these scores.

## A · Generalization to held-out regions

| Held-out measure, equally weighted regions and seeds | M09 · Pair | M10 · Triplet |
|---|---:|---:|
| Recognized the true target | 89.2% | 83.3% |
| Incorrect STOP one grid step from target | 56.0% | 32.2% |
| Incorrect STOP one step away on Z / X / Y | 39.4% / 63.3% / 65.2% | 5.0% / 43.3% / 48.3% |
| Incorrect STOP across all eligible off-target observations | 21.0% | 8.0% |
| Within-region AUC for target versus its six neighbors | 0.863 | 0.932 |
| Mean absolute correction error, grid steps per axis | 1.79 | 1.55 |
| All three signed correction amounts exactly right | 1.70% | 3.31% |
| Balanced decrease/hold/increase accuracy, Z / X / Y | 58.3% / 47.6% / 45.8% | 71.4% / 52.7% / 52.1% |

The paired triplet-minus-pair difference in one-step false stops was **−23.75 percentage points**, with a 95% region-bootstrap interval of **−30.69 to −17.15**. For target recognition it was **−5.83 points**, interval **−14.58 to +1.67**. Seeds were averaged within each region before paired resampling. These intervals describe variation across the 40 regions. Region-to-specimen identities remain unverified. [Full metrics and intervals](results/cnn/report16_primary/summary_seeds_0_1_2.csv) · [Per-seed results](results/cnn/report16_primary/seed_means_0_1_2.csv) · [Per-region results](results/cnn/report16_primary/region_metrics_seeds_0_1_2.csv)

![Paired STOP results over the 40 held-out regions](results/cnn/report16_primary/stop_comparison_0_1_2.png)

**Failures worth reviewing.** X and Y stigmator errors remain harder to distinguish than Z focus errors. In vol_24, vol_27 and vol_39, the triplet missed the expert setting on every tested seed. In vol_10, vol_11, vol_33 and vol_34, it accepted two thirds of immediate-neighbor observations on average. These results justify evaluating the cost and benefit of a third view in a controlled loop. The original 4.2% triplet near-error estimate was from one fold, one seed and a different 24-region fit.

## Training, calibration and scope

- **Model and data.** Two- and three-image versions of the same whole-frame CNN with 14 upstream Fourier features, trained from scratch. No accumulated probability map. Both see precisely the same centres and first flanks. We fit and evaluated five official folds at seeds 0, 1 and 2, producing 30 primary checkpoints. The primary GPU run took approximately 41 minutes on the RTX 4090, including inner fits, final fits and supervised scoring.
- **Selection.** Within each 32-region outer training pool, fit on 24 regions, select the duration (1–10 epochs) on the subsequent eight-region inner fold at a prespecified 80% target-recall operating point, and break near-error ties by correction MAE. At the selected epoch, pool target scores from four held-out blocks of eight inside the 32. Every calibration score was produced by a model fitted without that block and without the outer eight. Freeze its STOP threshold, reinitialize the weights and fit the selected number of epochs on all 32. Thresholds can shift in effectiveness after a refit. Each epoch uses 8,192 training draws, batch size 32. Each checkpoint records the split and operating point.
- **Coverage.** Each seed tests every one of the 40 regions once. The diagnostic requires both focus flanks to exist, yielding 19,538 eligible centres and 39,076 matched observations per method per seed. The test includes 40 physically distinct expert centres and 240 immediate neighbors per seed. Two flank orientations are scored for each position. The symmetric triplet uses the same three frames when their order is reversed. The full challenge has 25,346 starting positions; the outermost focus planes require a boundary rule in a controller replay.
- **Verification.** All three observation tests passed. The results audit checked distinct observation keys, matched pair/triplet populations, official split membership, and agreement between saved scores and STOP decisions. A separate direct PNG check on 37 held-out fold-0 pair observations reproduced all signed predictions and STOP scores within numerical tolerance. Earlier fold-0 results informed the design, so these regions have previously been examined. [Training code](scripts/report16_cnn.py) · [Results audit](scripts/report16_cnn_summary.py)

## B · Separate all-40 models

For comparison with an all-data forest or released PPO checkpoint, the all-40 branch of this experiment fits separate CNNs for each seed. The duration is the median of the five inner-selected durations for that method and seed. The STOP threshold is estimated from out-of-fold predictions on the 40 regions before a fresh fit on all 40. Its familiar-region scores are reported separately. Use the fold-specific models for generalization claims. [All-40 training code](scripts/report16_cnn_all40.py) · [All-40 models and scores](results/cnn/report16_all40)

All six final weights were verified. On their familiar regions the pair recognized 100.0% of targets and incorrectly accepted 54.2% of immediate neighbors. The triplet recognized 96.7% and accepted 12.5%, respectively. [In-sample scores by seed](results/cnn/report16_all40/in_sample_scores_by_seed.csv)

## Files for Claude

The primary checkpoints and predictions are under `results/cnn/report16_primary/seed{0,1,2}/{pair,triplet}/fold{0..4}/`. Each directory contains `model.pt`, the inner-selected duration, calibration threshold, final training history, per-region metrics and per-observation predictions. The `inner/` records identify the excluded groups for each calibration fit. [Primary run manifest](results/cnn/report16_primary/run.json) · [Example fold and checkpoint](results/cnn/report16_primary/seed0/triplet/fold0)

The matched 15/25/50-image AFAS replay, physical returns to the candidate location, open-world exits, and comparison to fold-trained PPO remain separate from this supervised training experiment.
