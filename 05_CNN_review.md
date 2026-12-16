# Whole-image AFAS CNN · pre-training code review

**Original handoff.** Claude reviewed the implementation before the authorized fold-0 training runs. This handoff covers supervised training and offline scoring. A closed-loop controller still needs a rollout to establish exact stops, wrong stops and images used.

## What Claude should check first

1. **Coordinates and signs.** The axis order is Z, X, Y. View zero is the location being scored. Each flank is encoded with its displacement **from that centre to the flank**. For a previous frame followed by a move to the centre, this is the negative of the executed move. The label is the signed correction **from the centre to the expert setting**. Model inputs are only images, polar features and relative displacements. In a symmetric acquisition the last physical position may be a flank. Any later controller must return to the intended location and count the move before claiming a correct STOP.
2. **A fair two- versus three-image test.** Both focus protocols use precisely the same centres and first flanks and require both flanks to exist. The pair receives the centre and one flank. The triplet adds the opposite flank. This first diagnostic omits the outermost focus planes. Both flank orientations are scored for each centre. Triplet predictions are invariant to their ordering. Average over regions for interpretation and avoid treating orientations as independent. A separate action-pair protocol handles all 12 legal one-axis movements and includes boundary locations when the pair exists.
3. **Dataset separation.** For a region test, the outer fold is held out, the following released fold is inner validation, and all remaining training regions fit the model. For a date test, hold out the specified date and reserve two whole remaining dates (at indices n//4 and 3n//4 in chronological order) for inner validation. Split before constructing observations. Training supplies the normalization. The signed-offset vocabulary is fixed at -5 through +5 on every axis for every split. Filenames, absolute coordinates, fold IDs and volume IDs never enter the network. An offset absent from a training fold may still be difficult to predict even when represented by the output head.
4. **STOP.** Training oversamples targets and near misses. The sigmoid is a score, with no claim of calibrated posterior probability. Inner validation sets the threshold at a prespecified target recall (default 80%, macro-weighted over volumes). Select the checkpoint by the lowest one-step false-stop rate at that operating point, breaking ties by offset error. The separate evaluate command uses the frozen checkpoint and threshold. These rates are per observation. Operating points for deployed trajectories need separate training-group calibration.
5. **Architecture and provenance.** This is a new small shared-weight CNN, trained from scratch. It receives the complete 388 × 388 grayscale frames. It fuses each full-frame embedding with 14 log-transformed original SEM-FASTGym measurements (12 polar sectors, total energy and weakest-direction sharpness). Three categorical heads predict signed per-axis corrections. A separate head scores STOP. These heads do not model a joint offset posterior. Source decoding uses the existing pinned dataset loader and the named Fourier columns come from the existing metric audit. The CNN is project code. [Source adapter](mic3/metrics.py) · [Upstream revision](mic3/upstream.py)

## Files and reproducibility

- [Observation builder and CNN](mic3/afas_cnn.py)
- [Training and held-out evaluation](scripts/07_train_afas_cnn.py)
- [Sign and input-matching tests](tests/test_afas_observations.py)

After review, use an environment with PyTorch, NumPy, pandas and the repository's existing dependencies. The default data location is the project's existing SEM-FASTGym checkout. The training command accepts the untracked metric table via an explicit path. Output directories must be new. For example, from this worktree the proposed first training commands are:

```powershell
python scripts/07_train_afas_cnn.py train --protocol focus-pair --fold 0 --seed 0 --table "../MIC3_AUTOFOCUS/results/01_metric_audit/metric_table.csv" --output results/cnn/pair_fold0_seed0
python scripts/07_train_afas_cnn.py train --protocol focus-triplet --fold 0 --seed 0 --table "../MIC3_AUTOFOCUS/results/01_metric_audit/metric_table.csv" --output results/cnn/triplet_fold0_seed0
```

Use the same seed, number of draws, inner split and target recall for both arms. To train on ordinary correction steps, choose `--protocol action-pair`. To hold out an acquisition date, replace `--fold 0` with `--holdout-date YYYY-MM-DD` using an actual date from the dataset manifest. Training writes the best checkpoint, model configuration, feature-table digest, split membership and validation history. After choices are frozen, `evaluate --checkpoint <best.pt> --table <same CSV> --output <new directory>` produces per-region and per-observation held-out scores. Compare only matched observation protocols when attributing a difference to the third image.
