"""Build the measured grids, external simulation and optional derived features."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import itertools
from pathlib import Path
import tempfile
import urllib.request
import shutil
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch

from sem_fastgym import oob_synth as sim
from afas.features import Fourier, measure
from afas.online import open_grid
from afas import provenance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch for {path}")


def records():
    with (DATA / "external.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["volume"] for r in rows] != [f"ext_{i:02}" for i in range(1, 41)]:
        raise ValueError("Incomplete external manifest")
    return rows


def download(sources, include_qps):
    """Fetch each archive once. Read only the explicitly named TIFF members."""
    sources.mkdir(exist_ok=True, parents=True)
    links = {}
    for row in records():
        dest = sources / Path(row["source"]).name
        if dest.exists():
            checked(dest, row["source_sha256"])
        elif row["license"].startswith("Unspecified") and not include_qps:
            print("Supply separately or use --include-qps after checking terms:", dest.name)
        else:
            links.setdefault(row["original_url"], {})[dest] = row
    for url, items in links.items():
        print("Downloading", url, flush=True)
        with tempfile.TemporaryDirectory(dir=sources) as tmp:
            archive = Path(tmp) / "download"
            request = urllib.request.Request(url, headers={"User-Agent": "PDS-Jena-MIC3/1.0"})
            with urllib.request.urlopen(request, timeout=180) as response, archive.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            for dest, row in items.items():
                member = row["archive_member"]
                if member:
                    with zipfile.ZipFile(archive) as z:
                        image = Path(tmp) / dest.name
                        image.write_bytes(z.read(member))
                else:
                    image = archive
                checked(image, row["source_sha256"])
                image.replace(dest)


class Reference:
    """A fixed crop is the defined reference, with an independent beam donor."""
    def __init__(self, row, sources):
        self.grid_id = row["volume"]
        source = sources / row["source"]
        checked(source, row["source_sha256"])
        x, y = int(row["x"]), int(row["y"])
        with Image.open(source) as source_image:
            self.center = np.asarray(source_image)[y:y+388, x:x+388].copy()
        if hashlib.sha256(self.center.tobytes()).hexdigest() != row["reference_sha256"]:
            raise ValueError("Wrong reference crop for " + self.grid_id)
        self.fit = sim.load_bundled_fit(row["donor"])
        self.synth = sim.GridSynth(self, self.fit)

    def image(self, p):
        if p == (0, 0, 0):
            return self.center
        anchor = tuple(max(-4, min(4, c)) for c in p)
        origin = (0, 0, 0) if anchor == p else anchor
        return self.synth._synth(self.fit, p, origin, 0)[0]


def renderer(vol, row, sources, dataset):
    if row:
        ref = Reference(row, sources)
        return 6, ref.image
    grid = sim.GridImages(dataset, vol)
    if len(set(grid.half)) != 1 or grid.half[0] not in (3, 4, 5):
        raise ValueError(f"Unexpected lattice {grid.half}")
    fit = sim.load_bundled_fit(vol, expected_n_images=len(grid._files) - 1)
    if fit is None:
        raise ValueError("Missing or incompatible beam calibration for " + vol)
    synth = sim.GridSynth(grid, fit)
    return grid.half[0] + 2, lambda p: synth.frame(p)[0]


def build(vol, row, args):
    path = args.grids / (vol + ".npy")
    radius, image = renderer(vol, row, args.sources, args.dataset)
    if args.check:
        grid = open_grid(path)
        if len(grid) != 2 * radius + 1:
            raise ValueError(f"Incorrect size for {vol}")
        points = [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4), (-2, 1, 0),
                  (1, -2, 2), (-3, 2, -1), (radius, -radius, radius - 1)]
        for p in points:
            np.testing.assert_array_equal(grid[tuple(i + radius for i in p)], image(p))
        return
    if path.exists():
        raise FileExistsError(f"Grid already present: {path}. Use --check to verify it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npy")
    grid = np.lib.format.open_memmap(tmp, mode="w+", dtype="u1", shape=(2*radius+1,)*3+(388,388))
    for p in itertools.product(range(-radius, radius+1), repeat=3):
        grid[tuple(i+radius for i in p)] = image(p)
    grid.flush()
    del grid
    tmp.replace(path)


def features(vol, args, fft, pool):
    grid = args.grids / (vol + ".npy")
    frames = open_grid(grid).reshape(-1, 388, 388)
    dest = args.features / (vol + ".npz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    polar, spectral = [], []
    for lo in range(0, len(frames), 64):
        batch = frames[lo:lo+64].copy()
        spectral.append(fft(batch).cpu().numpy())
        polar.extend(pool.map(measure, batch))
    fft_values = np.concatenate(spectral)
    tmp = dest.with_suffix(".partial.npz")
    np.savez(tmp, tok=fft_values[:, :240].reshape(-1, 15, 16), floor=fft_values[:, 240],
             raw=np.asarray(polar))
    tmp.replace(dest)
    provenance.record(dest, {
        "grid_sha256": provenance.digest(grid),
        "recipe": provenance.recipe("prepare.py", "afas/features.py", "sem_fastgym/features.py"),
        "device": args.device,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["download", "build", "features"])
    parser.add_argument("--split", choices=["familiar", "external"], default="external")
    parser.add_argument("--sources", type=Path, default=DATA / "sources")
    parser.add_argument("--dataset", type=Path, default=DATA / "sem_fastgym_v1")
    parser.add_argument("--grids", type=Path)
    parser.add_argument("--features", type=Path, default=DATA / "features")
    parser.add_argument("--volume", type=int, choices=range(1, 41), metavar="N")
    parser.add_argument("--check", action="store_true", help="Compare eight frames per grid")
    parser.add_argument("--include-qps", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    args = parser.parse_args()
    if args.task == "download":
        options = {word.split("=", 1)[0] for word in sys.argv[2:] if word.startswith("--")}
        unsupported = options - {"--sources", "--include-qps"}
        if unsupported:
            parser.error("Unsupported download options: " + ", ".join(sorted(unsupported)))
        return download(args.sources, args.include_qps)
    if args.include_qps:
        parser.error("--include-qps applies only to download")
    args.grids = args.grids or DATA / args.split
    if args.check and args.task != "build":
        parser.error("--check applies to build only")
    rows = [(i, row) for i, row in enumerate(records(), 1) if args.volume in (None, i)]
    if args.task == "build" and args.split == "external":
        missing = sorted({row["source"] for _, row in rows if not (args.sources / row["source"]).is_file()})
        if missing:
            parser.error(f"Missing TIFFs in {args.sources}: {', '.join(missing)}. See DATA.md for sources.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fft = Fourier(args.device) if args.task == "features" else None
    with ThreadPoolExecutor(args.workers) as pool:
        for i, row in rows:
            vol = row["volume"] if args.split == "external" else f"vol_{i:02}"
            if fft is None:
                build(vol, row if args.split == "external" else None, args)
            else:
                features(vol, args, fft, pool)
            print(vol, "OK", flush=True)


if __name__ == "__main__":
    main()
