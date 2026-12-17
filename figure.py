"""Recreate the final comparison from the per-region and per-episode observations."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from verify import ROOT, verified


def render(output):
    table = verified()
    labels = ["Authors’ PPO", "μIQA-AFAS", "FFT-Tuneformer\nContrastive Fourier",
              "FFT-Tuneformer\nμIQA-AFAS"]
    colors = ["#6B7E91", "#3676A5", "#008477", "#823662"]
    panels = [
        ("familiar15", "Familiar regions  ·  15 images", "Exact STOP (%)"),
        ("cpu", "CPU inference  ·  15-image budget", "Milliseconds per episode"),
        ("familiar10", "Familiar regions  ·  10 images", "Exact STOP (%)"),
        ("external15", "External textures  ·  15 images", "Exact STOP (%)"),
    ]
    fig, grid = plt.subplots(2, 2, figsize=(13.8, 8.6))
    fig.subplots_adjust(left=.065, right=.985, bottom=.155, top=.84, wspace=.17, hspace=.55)
    fig.text(.065, .945, "SEM autofocus and autostigmation", fontsize=21, weight="bold", color="#163047")
    fig.text(.065, .905, "Microscopy Hackathon 3    /    Challenge 3.25    /    PDS Jena", fontsize=11, color="#465C70")
    x = np.arange(4)
    for ax, (metric, title, ylabel) in zip(grid.flat, panels):
        cpu = metric == "cpu"
        y = table[metric].to_numpy()
        if cpu:
            errors = np.stack([y - table.q25, table.q75 - y])
        else:
            sd = table[metric + "_sd"].to_numpy()
            errors = np.stack([np.minimum(y, sd), sd])
        ax.bar(x, y, color=colors, width=.6, zorder=2)
        ax.errorbar(x, y, yerr=errors, fmt="none", ecolor="#192F43", lw=1.3, capsize=4, zorder=3)
        for i, value in enumerate(y):
            ax.text(i, value + errors[1, i] + (6 if cpu else 2),
                    f"{value:.1f}" if cpu else f"{value:.2f}%", ha="center",
                    fontsize=10.5, color="#162F44", weight="bold")
        ax.set_xticks(x, labels, fontsize=9)
        ax.set_title(title, fontsize=13, loc="left", weight="bold", pad=10, color="#163047")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_ylim(0, 325 if cpu else 125)
        ax.set_yticks(range(0, 301, 50) if cpu else range(0, 101, 25))
        ax.tick_params(length=0, pad=6, colors="#243E51")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE6EB", linewidth=.8)
    fig.text(.065, .058, "Rates show the mean ± SD across 40 regions. External blur and noise are simulated on 13 SEM images from 10 material groups.",
             fontsize=10, color="#40576A")
    fig.text(.065, .032, "CPU bars show median and interquartile range across 120 episodes per controller. Timing excludes acquisition, motion and image loading.",
             fontsize=10, color="#40576A")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    render(parser.parse_args().output)
