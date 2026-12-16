# Fold 0 · Two versus three full SEM images for deciding when to STOP

**Training and held-out evaluation complete.** With thresholds fixed on inner validation, both models recognized the target in 75% of test observations taken at the expert setting. The two-image model also said STOP in **38 of 96** observations exactly one grid step away. The three-image model did so in **4 of 96**, all along the Y stigmator. The third view substantially improved near-target discrimination on this fold. Whether that advantage pays for an extra acquisition requires closed-loop testing.

| Held-out measure, equal weight per region | Two images | Three images |
|---|---:|---:|
| Recognized the true target | 75.0% | 75.0% |
| Said STOP one step away | 39.6% | 4.2% |
| Said STOP one step away on Z / X / Y | 21.9% / 43.8% / 53.1% | 0% / 0% / 12.5% |
| Said STOP across all off-target views | 21.57% | 0.14% |
| Within-region AUC, target versus six immediate neighbors | 0.786 | 0.958 |
| Exact signed correction on Z / X / Y | 41.4% / 26.0% / 23.5% | 55.0% / 30.1% / 28.3% |
| All three signed correction amounts exactly right | 2.96% | 6.05% |
| Mean absolute correction error, grid steps per axis | 1.41 | 1.11 |
| Training plus inner validation, 10 epochs on RTX 4090 | 70.5 s | 89.8 s |

**What still fails.** The triplet missed the true target in vol_28 and vol_39. Its one-step wrong stops came from vol_09 and vol_39. Both orientations of each symmetric triplet are in the test set, so its four wrong-stop observations represent two distinct off-target positions. The 96 neighbor observations contain 48 physical neighbors; the 16 target observations contain eight physical targets. AUC measures ranking within a region. The operating threshold was fixed across regions. [Per-region triplet scores](results/cnn/fold0_seed0/triplet_test/per_region.csv) · [Per-region pair scores](results/cnn/fold0_seed0/pair_test/per_region.csv)

**What was trained.** One seed, 24 training regions, eight inner-validation regions and eight held-out test regions. Each arm saw the same sampled centres and first flanks. Both used the same shared CNN, full 388 × 388 grayscale frames and 14 upstream Fourier values per frame. The triplet also received the opposite focus flank. There was no accumulated probability map. We ran 8,192 draws per epoch for ten epochs per arm. The recorded times sum the training and validation epoch timers and exclude setup and final test scoring. Both runs used a single loader process and a decoded-frame cache. The initial Windows multiprocessing loader failed before its first training batch.

**Checkpoint selection.** At the preset inner-validation target recall of 80%, minimize one-step false stops and break ties using correction error. Finite target counts make the attained recall discrete. The selected pair was epoch 6 (threshold 0.00009256), and the triplet was epoch 5 (0.22477). Each was evaluated once on the same 6,496 held-out observations at 3,248 unique centre positions. The stored test score curves are descriptive; they were not used to select checkpoints or deployed thresholds. [Pair checkpoint](results/cnn/fold0_seed0/pair/best.pt) · [Triplet checkpoint](results/cnn/fold0_seed0/triplet/best.pt) · [Score curves](results/cnn/fold0_seed0/heldout_score_curves.csv)

**Review notes.** The output vocabulary is now fixed at −5 through +5 on all three axes for every fold. This leaves the fold-0 architecture unchanged. The date-split code now reserves two remaining whole dates for validation; all seven partitions were checked for disjointness. No date-holdout training was run. Both observation tests passed. These scores cover exact target recognition and offset estimation, with the outermost focus planes excluded to ensure both flanks exist. They do not measure AFAS success at 15, 25 or 50 images, demonstrate unseen-specimen transfer, or establish a win over PPO.

**For Claude's audit.** Both output directories contain configuration, split membership, metric table digest, validation history and best weights. Both test directories contain predictions, per-region results and the frozen STOP threshold. The paired comparison script verifies identical observation keys and computes the diagnostic score curves. [Training code](scripts/07_train_afas_cnn.py) · [Comparison code](scripts/compare_afas_focus_inputs.py) · [Paired diagnostics](results/cnn/fold0_seed0/paired_diagnostics.csv)
