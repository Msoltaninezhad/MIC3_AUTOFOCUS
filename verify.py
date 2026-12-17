"""Validate the distribution, the regional scores and the paired CPU study."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile
import warnings

import numpy as np
import pandas as pd

from afas.catalog import MANIFEST, MODELS, WEIGHTS, seeds, verify_file

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files():
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        verify_file(ROOT / name, checksum)
    require(set(p.name for p in WEIGHTS.iterdir()) == set(MANIFEST["files"]) | {"manifest.json"},
            "Unexpected or missing model file")
    for name, value in MANIFEST["files"].items():
        verify_file(WEIGHTS / name, value)


def summarise(raw, timings):
    """Average available seeds within a region, then give each region one vote."""
    keys = ["model", "seed", "split", "budget", "volume"]
    sizes = {f"vol_{j:02}": n for j, n in enumerate(
        json.loads((ROOT / "configs/region_sizes.json").read_text()), 1)}
    require(len(sizes) == 40 and sum(sizes.values()) == 25346, "Measured start counts")
    expected = {(m, s, split, b, v): count
                for m in MODELS for s in seeds(m) for b in (10, 15)
                for split, groups in [("familiar", sizes),
                                      ("external", {f"ext_{i:02}": 729 for i in range(1, 41)})]
                for v, count in groups.items()}
    require(raw.set_index(keys, verify_integrity=True).starts.to_dict() == expected,
            "Missing, duplicate or unexpected regional cases")
    for field in ("exact", "wrong"):
        counts = raw[field] * raw.starts / 100
        require(np.isclose(counts, counts.round(), atol=1e-7, rtol=0).all(), "Fractional outcome count")
        require(raw[field].between(0, 100).all(), "Invalid rate")
    require((raw.exact + raw.wrong <= 100 + 1e-8).all(), "Invalid STOP totals")
    require(((raw.images >= 1) & (raw.images <= raw.budget)).all(), "Invalid image cost")
    stats = raw.groupby(["model", "split", "budget", "volume"])[["exact", "wrong", "images"]].mean()
    timing_keys = ["model", "rep", "volume"]
    trials = {(m, r, f"ext_{i:02}") for m in MODELS for r in (1, 2, 3) for i in range(1, 41)}
    require(set(timings.set_index(timing_keys, verify_integrity=True).index) == trials,
            "Incomplete CPU experiment")
    require(timings.budget.eq(15).all(), "CPU budget mismatch")
    coordinates = ["start_z", "start_x", "start_y"]
    require(timings.groupby("volume")[coordinates].nunique().eq(1).all().all(), "Unmatched starts")
    require(timings[coordinates].abs().le(4).all().all(), "Invalid timed start")
    require(timings.groupby(["model", "volume"])[["actions", "images", "outcome"]]
            .nunique().eq(1).all().all(), "Changed actions between repeats")
    frame_lists = timings.frame_ns.map(lambda x: list(map(int, x.split())))
    require((frame_lists.map(len) == timings.processed_frames).all(), "Frame count mismatch")
    require((frame_lists.map(min) > 0).all(), "Nonpositive CPU duration")
    np.testing.assert_allclose(frame_lists.map(sum) / 1e6, timings.ms, rtol=0, atol=1e-8)
    rows = []
    for key, name in MODELS.items():
        row = dict(model=key, controller=name)
        for split in ("familiar", "external"):
            for budget in (10, 15):
                g = stats.loc[(key, split, budget)]
                row[split + str(budget)] = g.exact.mean()
                row[split + str(budget) + "_sd"] = g.exact.std(ddof=1)
                if split == "external" and budget == 15:
                    row["wrong15"] = g.wrong.mean()
                    row["images15"] = g.images.mean()
        times = timings.loc[timings.model == key, "ms"]
        row["cpu"], row["q25"], row["q75"] = times.median(), times.quantile(.25), times.quantile(.75)
        rows.append(row)
    return pd.DataFrame(rows)


def check_episodes(raw):
    """Reconstruct every regional statistic from the ordered outcome and cost pairs."""
    groups = raw.groupby(["split", "model", "seed", "budget"])
    expected = {"_".join(map(str, key)) for key in groups.groups}
    with np.load(RESULTS / "episodes.npz", allow_pickle=False) as archive:
        require(set(archive.files) == expected, "Incomplete per-start evidence")
        for key, frame in groups:
            a = archive["_".join(map(str, key))]
            frame = frame.sort_values("volume")
            require(a.shape == (frame.starts.sum(), 2) and a.dtype == np.uint8, "Unexpected episode array")
            status, cost = a.T
            require((status <= 3).all() and (cost >= 1).all() and (cost <= key[3]).all(), "Invalid termination")
            require((cost[status == 2] == key[3]).all(), "Timeout before last image")
            i = 0
            for row in frame.itertuples():
                j = i + row.starts
                group = status[i:j]
                actual = [100 * (group == 0).mean(), 100 * (group == 1).mean(), cost[i:j].mean()]
                np.testing.assert_allclose(actual, [row.exact, row.wrong, row.images], atol=1e-8, rtol=0)
                i = j


def verified(deck=None, strict_deck=False):
    raw = pd.read_csv(RESULTS / "regions.csv")
    times = pd.read_csv(RESULTS / "cpu.csv")
    summary = summarise(raw, times)
    check_episodes(raw)
    saved = json.loads((RESULTS / "slide5.json").read_text(encoding="utf-8"))
    labels = []
    for metric in ("familiar15", "cpu", "familiar10", "external15"):
        for _, row in summary.iterrows():
            rendered = f"{row[metric]:.1f}" if metric == "cpu" else f"{row[metric]:.2f}%"
            require(rendered == saved["values"][metric][row.model], f"Slide mismatch {metric} {row.model}")
            labels.append(rendered)
    if deck is not None:
        if hashlib.sha256(deck.read_bytes()).hexdigest() != saved["sha256"]:
            require(not strict_deck, "PowerPoint SHA-256 differs from the submission copy")
            warnings.warn("PowerPoint file differs from the frozen copy. Checking slide 5 labels directly.")
        with zipfile.ZipFile(deck) as ppt:
            slide = ET.fromstring(ppt.read("ppt/slides/slide5.xml"))
            numbers = [el.text.strip() for el in slide.findall(".//{*}t")
                       if el.text and re.fullmatch(r"\d+\.\d+%?", el.text.strip())]
        require(numbers == labels, "PowerPoint labels differ")
        heading = " ".join(el.text or "" for el in slide.findall(".//{*}t"))
        for title in ("Authors", "PPO", "\u03bcIQA-AFAS", "FFT-Tuneformer", "Contrastive Fourier"):
            require(title in heading, f"Slide 5 missing {title}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deck", type=Path, help="Optional original submission PowerPoint")
    parser.add_argument("--strict-deck", action="store_true", help="Require the submitted deck SHA-256")
    args = parser.parse_args()
    if args.strict_deck and not args.deck:
        parser.error("--strict-deck requires --deck")
    verify_files()
    table = verified(args.deck, args.strict_deck)
    pd.testing.assert_frame_equal(table, pd.read_csv(RESULTS / "summary.csv"), rtol=1e-9, atol=1e-9)
    print("Verified files, 654072 budget outcomes, 960 regional rows, 480 CPU episodes and 16 presentation values.")
    print(table[["model", "familiar15", "cpu", "familiar10", "external15"]].round(4).to_string(index=False))
