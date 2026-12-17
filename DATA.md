# Data and source provenance

Run commands from the directory containing `README.md`. The archive contains the beam fits, checkpoint files and numeric evidence. Obtain the micrographs directly from their providers. No private workspace, stored features or absolute path is required.

## Measured SEM-FASTGym V1.0 data

The authors provide 25,346 micrographs in 40 cubic lattices from 10 specimens on a Hitachi SU7000. See the [dataset record](https://doi.org/10.5281/zenodo.25042491) and [upstream project](https://github.com/zzy-kevin/SEM-FASTGym). Download the official data and render the two additional boundary steps used during evaluation.

```powershell
python scripts/download_dataset.py
python prepare.py build --split familiar
python prepare.py build --split familiar --check
```

The downloader checks the Zenodo checksum if the record provides one. With an existing archive use `python scripts/download_dataset.py --local-zip path/to/SEM-FASTGym_v1.0.zip` after verifying it against the record. Local mode does not fetch a checksum. The downloader validates the index, all 40 labeled directories and their expected image counts before and after extraction. Check that `data/sem_fastgym_v1/` contains `volumes.csv` and `vol_01/` through `vol_40/` with their PNGs and `dataset_labels.csv` files.

The recorded cube has half-width 3, 4 or 5. Each recorded position supplies one start. The reference setting is (0, 0, 0). The additional margin supports travel beyond the measured lattice and contributes no extra starts. The supplied V1 beam fits generate only the unmeasured margin for this split.

## External synthetic benchmark

[The manifest](data/external.csv) records every crop and the unmodified source TIFF checksum. Repeated source filenames are intentional. The 40 regions come from 13 source images.

| Source | Files | Acquisition and terms |
|---|---:|---|
| MUSE, Nicola Angeli | 2 | [Butterfly wing](https://commons.wikimedia.org/wiki/File:Butterfly_wings_5000x_-_SEM_MUSE.tif) and [human hair](https://commons.wikimedia.org/wiki/File:Human_hair_2000X_-_SEM_MUSE.tif), CC BY-SA 3.0 |
| Klinkmüller, Kemnitz, Schreurs and Rosenau | 8 | [GFZ archive](https://doi.org/10.5880/GFZ.4.1.2016.004), CC BY 4.0 |
| Arkhipova, Boiko, Oganov, Kashin, Gordeev and Ananikov | 3 | [Figshare version 2](https://doi.org/10.6084/m9.figshare.31281778.v2), QPS1, QPS4 and QPS7. The retrieved record did not specify a license. Check the provider's terms before use or redistribution. |

The default download fetches the two MUSE images and extracts eight TIFFs from the GFZ archive. For QPS, obtain the three members named in the manifest manually or use the second command if appropriate under the source terms. The full Figshare archive is about 5 GB. Downloads require internet access and the providers may change their direct URLs.

```powershell
python prepare.py download
python prepare.py download --include-qps
python prepare.py build --split external
python prepare.py build --split external --check
```

For manual download, use the manifest's `source_url` or `original_url`, extract only the indicated `archive_member` where present, and put the TIFF files directly in `data/sources/` under the exact `source` names. Preserve the native pixels and file bytes. The manual path is also the fallback if a host blocks automatic requests. To list the required filenames, run `python -c "import pandas as pd; print(pd.read_csv('data/external.csv').source.unique())"`.

The build checks both the source SHA-256 and the reference crop SHA-256. Each region uses a fixed 388 × 388 crop at the specified x and y offsets. The unmodified crop is the defined reference. The SEM-FASTGym simulator uses donor fits from vol_01, vol_14, vol_16 and vol_29 with noise draw 0. For a margin point the renderer first constructs the nearest interior boundary image. Each external grid has 13³ frames with 9³ interior starts at offsets −4 through +4, plus two travel steps per side. The complete external split has 29,160 starts.

## File layout and processing

A grid is a uint8 NumPy array in Z, X, Y, height, width order. External grids require about 13.3 GB. Allow at least 40 GB of working space for both splits, downloads and derived features, with additional space for optional training. A build creates new grids and refuses to overwrite an existing one. For a single volume, pass `--volume 1` through `--volume 40`. If you already built the first grid, run the remaining volumes with `2..40 | ForEach-Object { python prepare.py build --volume $_ }` in PowerShell.

`--check` compares eight fresh positions per region against existing pixels. Use `--sources`, `--dataset` and `--grids` to point to other directories. For the original CUDA processing path install the GPU environment in [PROTOCOL.md](PROTOCOL.md), then run the following commands.

```powershell
python prepare.py features --split familiar --device cuda
python prepare.py features --split external --device cuda
```

Using `--device cpu` also works. This stage writes the 20 measurements, 15 × 16 spectral bins and the high-frequency noise estimate per image to `data/features/`. Each new feature file has a JSON sidecar with the volume name and SHA-256 digests of the source grid, generating code and output. Keep each sidecar with its table. Training requires them. Evaluation verifies them when present and also accepts older reference tables without sidecars. The feature files are generated locally and excluded from the submission. Raw-image CPU timing bypasses these features.
