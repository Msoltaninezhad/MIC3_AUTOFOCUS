# Evaluation and training protocol

## Frozen controllers

| Controller | Input and decision |
|---|---|
| Authors’ PPO | The released all-40 ONNX actor uses the authors’ 47-value observation with two image measurements, movement history and neighboring observations. OpenCV DNN executes the actor on the CPU. |
| μIQA-AFAS | A +1 Z probe creates the first image pair. Three forests predict signed axis corrections. A 160-input network uses the measurements, changes, votes, four recent transitions and previously attempted moves. A proposed STOP can trigger an X/Y check. |
| FFT-Tuneformer — Contrastive Fourier | A four-layer causal Transformer reads Fourier changes relative to the first and previous frames, the noise floor and relative movement. The contrastive projection is used only during fitting. |
| FFT-Tuneformer — μIQA-AFAS | The Transformer fuses Fourier inputs with nine centered direction probabilities from the seed-0 forests. A proposed STOP can trigger the same X/Y check. This controller uses its own fitted Transformer weights. |

Both FFT-Tuneformer controllers predict a distribution over 11³ possible reference offsets relative to the first frame. The planner minimizes expected remaining moves, penalizes exit risk above 0.02 and favors Z for ties. A posterior of at least 0.85 at the current position proposes STOP. During X/Y verification a controller with at least six images left probes +1 and −1 on X, returns to the sharpest setting if needed, then repeats on Y. Probes and returns count. With fewer than six images left it accepts the proposed STOP immediately. The 10-image and 15-image policies therefore need separate evaluation.

## Exhaustive replay

For portable CPU evaluation use the README setup and omit `--strict`. The exhaustive reference replay used Windows, Python 3.10.9, PyTorch 2.5.1+cu121 and an RTX 4090 with BF16 for the Transformer batches. For the reference neural batch path install a CUDA-enabled PyTorch build in a separate environment with a BF16-capable GPU. The following example matches the CUDA 12.1 build used on an RTX 4090.

```powershell
python -m venv .gpu
.\.gpu\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Generate the feature tables following [DATA.md](DATA.md). Then run both commands.

```powershell
python evaluate.py --split familiar --device cuda --strict
python evaluate.py --split external --device cuda --strict
```

Use `--model Pred-XY` to select just one controller. For example, run `python evaluate.py --split external --device cpu --model Pred-XY`. In a separate CPU FP32 check, external success within 15 images was 82.41% for Contrastive Fourier and 88.22% for the hybrid. Of 29,160 starts, 1,105 and 1,065 respectively differed from the reference in outcome or image count. Precision, libraries and hardware differed together. The default batch size is 4,096. A smaller `--batch` uses less memory. CPU FP32, CUDA BF16, small changes to preprocessing, and batch sizes can change a decision near a threshold. Without `--strict` the script still prints the numbers of differing episodes and regions. With it, any disagreement fails the run. The CSV files under `outputs/evaluation/` include starting coordinates, termination reason and billed images.

- Each interior point supplies one episode. The first image counts. Any attempted departure beyond the two-step margin costs one acquisition and terminates the episode. Timeout, wrong STOP and grid exit all count as failures. Passing through the center without an exact STOP does not count as success.
- For each budget and region, divide exact stops by all starts. For μIQA-AFAS average seeds 0, 1 and 2 within each region. The authors supply one PPO policy. Both FFT-Tuneformer controllers use seed 0. Report the mean and sample SD of the 40 region values. This weights regions equally even when their grid sizes differ.
- The 654,072 observations comprise 54,506 starts × six model and seed configurations × two budgets. Budgets, repeated seeds and nearby starts are dependent. Treat variation across regions as descriptive.
- `results/episodes.npz` uses keys of the form `external_Pred-XY_0_15`. Each array contains outcome code and image count, sorted by volume then Z, X and Y in ascending order. Codes 0–3 mean success, wrong STOP, timeout and grid exit. `results/regions.csv` records the independent regional targets. `verify.py` reconstructs them and the final slide statistics. `figure.py` regenerates the four-panel comparison.

## CPU benchmark

Use a separate Python 3.11 environment for timing. The reference build used CPU-only PyTorch 2.5.1, NumPy 1.26.4 and OpenCV 4.10.0. The external raw grids are required.

```powershell
python -m venv .cpu
.\.cpu\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python benchmark_cpu.py --check-only
python benchmark_cpu.py
```

Run on an otherwise idle machine. Use `--threads 6 --cores 12 14 16 18 20 22 --avx2` only if those logical processors map to six distinct available physical cores and the CPU supports AVX2. These are the original Windows Ryzen 9 7900X settings. On another host choose an equivalent one-thread-per-core affinity list or omit affinity. The benchmark reports the effective CPU configuration.

The script warms each controller once at the center, then runs three independently shuffled passes over the same 40 starts, one per external region. It randomizes controller order within each start using seed 34013. Each controller uses seed 0, one episode at a time, with six CPU threads by default and a 15-image limit. Time starts with decoded pixels and includes reset, feature extraction, history updates and decisions. It excludes disk I/O, model loading, image acquisition and microscope motion. The primary statistic is the median of 120 episode durations. The whiskers span the 25th and 75th percentiles.

The published values come from two historical sessions using that protocol. Session A supplied μIQA-AFAS and Contrastive Fourier. Session B supplied Authors’ PPO and the hybrid. The sessions contained different comparison sets. The four-controller rerun produces a new matched measurement in `outputs/cpu/`. Preserve the original session medians when reproducing slide 5. Both modes exit with an error on any trace mismatch. Run the check first. The check-only mode replays all 160 distinct model/start combinations and checks actions, costs and outcomes independently of wall time.

## Optional fitting from scratch

Use a fresh extraction for a new fit. Keep the same data, configuration and output directory when resuming an interrupted fit. These commands are independent of inference. Start in the GPU environment with the measured dataset and its derived features. Keep the 40 external grids outside every fit, development split, threshold choice and early-stopping calculation.

```powershell
python -m training.augment
python -m training.forests
python -m training.train fourier
python -m training.train hybrid
```

1. The augmentation script checks the reference pixels, beam fit recipe, seed and output digest before reusing a generated volume. It makes 40 training and ten development grids from original textures paired with other measured beam fits. It uses the frozen assignments in `configs/training_pairs.json`. These generated training grids use a GPU approximation. External evaluation uses the upstream simulator.
2. Forests use 2,048 sampled transitions per region, three axes and 200 trees per axis. The history classifier learns from oracle and policy trajectories. A masked auxiliary learner contributes training trajectories. Only the full history policy is exported. Five-fold cross-fitting omits the corresponding measured region fold. For the hybrid, the out-of-fold inputs also omit the beam donor fold, potentially leaving 24 training regions. The deployed predictor uses all 40 regions.
3. Both FFT-Tuneformer fits use AdamW, seed 0, 304 warm-up updates, a cosine schedule and a 20,000-update cap. Joint reference-offset cross-entropy includes STOP at the current position. Marginal axis losses also contribute. Contrastive Fourier adds a supervised contrastive term with temperature 0.1 and weight ramping to 0.1. Positive examples match signed state and movement across four acquisition dates. The hybrid learns a separate residual branch from the out-of-fold predictions.
4. Every 500 updates, compare mean development exact STOP at 10 and 15 images, breaking ties by lower wrong STOP at 15 and then loss. The archived selections were updates 7,000 and 8,000 for Contrastive Fourier and the hybrid. X/Y verification is an inference rule. Reusing a completed fit requires the same inputs, training recipe and exported NPZ digest. The scripts resume from local optimizer state under `outputs/trained/` and never replace the frozen submission weights.

### Optional reproduction of the authors’ PPO

The submission uses the authors’ published all-40 policy. To fit a new instance of their deployment recipe in a clean CPU environment, install `requirements-ppo.txt` after installing the CPU PyTorch wheel, then run the following from the project root.

```powershell
python -m pip install -r requirements-ppo.txt
python scripts/build_feature_tables.py --workers 8
python scripts/build_oob_tables.py --margin 3 --workers 8
python scripts/train_deploy_model.py
```

The deployment script builds its own all-40 interpolation tables, fits 3.5 million timesteps and exports to `outputs/deploy/plain47_64_64_32_all40/`. ONNX and ONNX Runtime are required for export. The released actor runs through OpenCV without them.

### Evaluate new weights separately

After all Jena fits finish, run `python -m training.assemble` to create `outputs/refit/` using the original PPO. To use a newly exported PPO, pass `--ppo outputs/deploy/plain47_64_64_32_all40` when assembling. Choose an unused output directory for each set. In PowerShell, set `$env:AFAS_CHECKPOINTS = "outputs/refit"` before running inference or evaluation. Clear that variable with `Remove-Item Env:AFAS_CHECKPOINTS` to return to the released files. New fits can differ from the frozen results.

## Verification scope

The packaged evaluation was checked on both complete splits using existing image feature tables, with a freshly processed first region for each split. The online CPU replay used decoded frames for all four controllers and all 40 paired starts. Eight regenerated positions per external region matched the local grids. One measured grid was reconstructed from source. The 251,880-row forest design matched the original training-input hash. Both FFT-Tuneformer checkpoints reproduced the stored 10- and 15-image development scores using archived inputs. No weights were fitted. Individual records were compared with older archives for 501,996 budget outcomes. For the other 152,076 familiar μIQA-AFAS cases, the independent comparison used per-region totals. Dataset hosting, clean online installation and end-to-end retraining were outside these checks.
