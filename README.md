# Hybrid FFT-Tuneformer with μIQA-AFAS

**Microscopy Hackathon 3 · Challenge 3.25 · PDS Jena · 17 December 2026**

Mohammad Soltaninezhad, Ravi-Teja Vulchi, Jawad Kamran, Shuxia Guo and Thomas Bocklitz

Leibniz Institute of Photonic Technology and Friedrich Schiller University Jena, Germany

We compare four controllers for autofocus and astigmatism correction in scanning electron microscopy (SEM). Each controller sees one image at a time and chooses whether to adjust focus (Z), adjust a stigmator (X or Y), or stop. The hybrid combines Fourier features, recent movements and the correction probabilities from three random forests.

**To reproduce the numbers on slide 5**, follow the [CPU quick start](#cpu-quick-start). It uses the included experiment records. To run the four controllers again on micrographs, follow the [image replay](#replay-the-controllers-from-images). Neither path requires retraining.

## Reported results

![Slide 5 from the PDS Jena presentation comparing the four controllers on accuracy, CPU time, the ten-image budget and external generalization](results/slide5.png)

<details>
<summary>View the 16 values as a table</summary>

| Controller | Familiar ≤15 images | CPU ms per episode | Familiar ≤10 images | External ≤15 images |
|---|---:|---:|---:|---:|
| Authors’ PPO | 22.26% | 210.1 | 2.58% | 10.18% |
| μIQA-AFAS | **93.41%** | 209.1 | 88.81% | 31.60% |
| FFT-Tuneformer — Contrastive Fourier | 89.17% | **65.7** | 82.06% | 82.49% |
| FFT-Tuneformer — μIQA-AFAS | 92.80% | 253.8 | **89.72%** | **88.17%** |

</details>

**Success** requires an explicit STOP at the reference setting `(Z, X, Y) = (0, 0, 0)` within the image budget. The first image, probes and returns all count. We average seeds within each region, then give each of the 40 regions equal weight.

- **Familiar** covers 25,346 starts in the 40 measured SEM-FASTGym training regions.
- **External** covers 29,160 starts on 40 crops from 13 SEM images of ten material groups excluded from training. We simulated blur and noise using four beam calibrations from the training set. Earlier evaluations informed model design. Independent measured external stacks remain to be tested.
- **CPU time** is the median processing time over 120 episodes per controller, excluding loading, acquisition and microscope motion. The two timing sessions used the same starts and protocol.

## CPU quick start

Use Python 3.11. This check requires no GPU or image downloads. If you downloaded the ZIP, extract it, open a terminal in the folder containing `README.md` and start with the third command.

```bash
git clone https://github.com/Msoltaninezhad/MIC3_AUTOFOCUS.git
cd MIC3_AUTOFOCUS
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Install the dependencies and regenerate the results.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify.py
python figure.py
```

**What to expect**

1. `verify.py` checks the file and checkpoint hashes, reconstructs regional results from [per-start records](results/episodes.npz), checks [CPU timings](results/cpu.csv) and prints the four-controller table. A successful run confirms **654,072 outcomes, 960 regional rows, 480 CPU episodes and 16 presentation values**.
2. `figure.py` plots the same values in four panels and saves `outputs/figures/comparison.png`. The image above is the original presentation slide. The [full results table](results/summary.csv) includes the sample standard deviation across regions for each rate and the quartiles for CPU time.

To save the recalculated table as a new CSV after generating the figure, run

```bash
python -c "from verify import verified; verified().to_csv('outputs/summary.csv', index=False)"
```

## Replay the controllers from images

This path runs inference with the [included checkpoints](checkpoints/). Allow at least 40 GB of working space. The commands below assume an empty data workspace apart from the supplied [crop manifest](data/external.csv).

### 1. Prepare the reference environment

For exact comparison we used Python 3.10.9, PyTorch 2.5.1 with CUDA 12.1, an RTX 4090, BF16 Transformer inference and batches of 4,096. Use the [GPU setup instructions](PROTOCOL.md#exhaustive-replay) in a separate environment. For a CPU replay, keep the quick-start environment, replace `cuda` with `cpu` below and omit `--strict`. CPU FP32 can change individual decisions.

### 2. Download the sources and build the grids

The external benchmark requires all 13 source TIFFs. The default downloader fetches ten. Check the [QPS source terms and filenames](DATA.md#external-synthetic-benchmark) before using `--include-qps` for the other three. Alternatively, place those three files in `data/sources/` and omit that flag.

```bash
python scripts/download_dataset.py
python prepare.py download --include-qps
python prepare.py build --split familiar
python prepare.py build --split external
python prepare.py build --split familiar --check
python prepare.py build --split external --check
```

For manual downloads, an existing dataset or a single grid, see [Data preparation](DATA.md). A build refuses to overwrite an existing grid.

### 3. Run both image budgets

```bash
python prepare.py features --split familiar --device cuda
python prepare.py features --split external --device cuda
python evaluate.py --split familiar --device cuda --strict
python evaluate.py --split external --device cuda --strict
```

Each evaluation runs all four controllers at 10 and 15 images and writes per-start CSV files to `outputs/evaluation/`. An exact replay reports zero differences in regions and episodes. The six model and seed configurations comprise three seeds for μIQA-AFAS and one for each other controller.

To inspect a single episode, use one of the model IDs below with the same starting coordinates in Z, X, Y order.

```bash
python infer.py data/external/ext_01.npy --model M00 --start -3 0 -4
python infer.py data/external/ext_01.npy --model M02-AO --start -3 0 -4
python infer.py data/external/ext_01.npy --model RFm-F+C --start -3 0 -4
python infer.py data/external/ext_01.npy --model Pred-XY --start -3 0 -4
```

These commands follow the table order. Each returns a JSON trace with the outcome, image count and actions. Action 0 means STOP. [The move list](afas/catalog.py) defines actions 1–12.

### 4. Measure CPU speed

Use the [separate CPU timing environment](PROTOCOL.md#cpu-benchmark) and the external image grids. On an idle machine, run

```bash
python benchmark_cpu.py --check-only
python benchmark_cpu.py
```

The first command compares 160 action traces with the reference. The second runs three shuffled passes over the same 40 starts per controller and saves new measurements under `outputs/cpu/`. Wall time depends on the machine. The published medians come from [the original timing records](results/cpu.csv).

## Tests, training and attribution

- Run `python -m unittest discover -s tests -v` in the quick-start environment. The optional real-image test runs when `AFAS_EXTERNAL_GRIDS` points to a directory containing `ext_03.npy`.
- [Experimental protocol](PROTOCOL.md) describes the controllers, scoring, CPU sessions, optional training and checkpoint selection.
- [Data sources](DATA.md) and [credits, citations and licensing](NOTICE.md) cover SEM-FASTGym, the authors’ PPO, the external images and the PDS Jena contribution.
