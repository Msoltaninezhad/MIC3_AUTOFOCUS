"""Audit fold membership, pair observations, and aggregate Report 16 supervised scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import roc_auc_score


def summarize(root, seeds):
    manifest = json.loads((root / "run.json").read_text())
    keys = ["volume", "filename", "iz", "ix", "iy", "flank_dz", "flank_dx", "flank_dy"]
    groups = []
    for seed in seeds:
        for fold in manifest["folds"]:
            previous = None
            for arm in manifest["arms"]:
                path = root / f"seed{seed}" / arm / f"fold{fold['fold']}"
                report = json.loads((path / "metrics.json").read_text())
                splits = report["config"]["splits"]
                if set(splits["test"]) != set(fold["val"]) or set(splits["train"]) != set(fold["train"]):
                    raise ValueError(f"{path}: wrong split")
                df = pd.read_csv(path / "predictions.csv.gz", float_precision="round_trip")
                if df.duplicated(keys).any() or set(df.volume) != set(splits["test"]):
                    raise ValueError(f"{path}: invalid observation identities")
                if previous is not None and not previous.equals(df[keys]):
                    raise ValueError("Arms saw different observations")
                previous = df[keys]
                rates = pd.read_csv(path / "per_region.csv").set_index("volume")
                for volume, g in df.groupby("volume"):
                    d = g[["iz", "ix", "iy"]].abs().sum(axis=1)
                    near = d <= 1
                    stop = g.stop_score.astype("float32") >= report["threshold"]
                    row = rates.loc[volume].to_dict()
                    if not np.isclose(stop[d == 0].mean(), row["target_recall"]):
                        raise ValueError(f"{path}: threshold disagrees with exported scores")
                    if not np.isclose(stop[d == 1].mean(), row["one_step_false_stop"]):
                        raise ValueError(f"{path}: wrong near-neighbor rate")
                    row.update(arm=arm, seed=seed, fold=fold["fold"], volume=volume,
                               epoch=report["config"]["epochs"], centres=g.filename.nunique(),
                               target_views=int((d == 0).sum()), near_views=int((d == 1).sum()),
                               recognized=int(stop[d == 0].sum()), false_near=int(stop[d == 1].sum()),
                               target_vs_near_auc=roc_auc_score(d[near] == 0, g.stop_score[near]))
                    for axis in ("z", "x", "y"):
                        truth = -np.sign(g["i" + axis].to_numpy())
                        guess = np.sign(g["pred_" + axis].to_numpy())
                        row[f"balanced_direction_{axis}"] = np.mean([
                            (guess[truth == sign] == sign).mean() for sign in np.unique(truth)
                        ])
                    groups.append(row)
    df = pd.DataFrame(groups)
    if len(df) != 2 * len(seeds) * 40:
        raise ValueError("Missing groups")
    suffix = "_".join(str(s) for s in seeds)
    df.to_csv(root / f"region_metrics_seeds_{suffix}.csv", index=False)
    metrics = ["target_recall", "one_step_false_stop", "off_target_false_stop", "offset_mae_steps",
               "all_three_offsets_exact", "target_vs_near_auc",
               "one_step_false_stop_z", "one_step_false_stop_x", "one_step_false_stop_y",
               "balanced_direction_z", "balanced_direction_x", "balanced_direction_y"]
    per_seed = df.groupby(["arm", "seed"])[metrics].mean()
    per_seed.to_csv(root / f"seed_means_{suffix}.csv")
    region = df.groupby(["arm", "volume"])[metrics].mean()
    diff = region.loc["triplet"] - region.loc["pair"]
    rng = np.random.default_rng(42)
    boot = diff.to_numpy()[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
    summary = pd.DataFrame({"pair": region.loc["pair"].mean(),
                            "triplet": region.loc["triplet"].mean(),
                            "paired_delta": diff.mean(), "region_ci_low": np.quantile(boot, .025, axis=0),
                            "region_ci_high": np.quantile(boot, .975, axis=0)})
    summary.to_csv(root / f"summary_seeds_{suffix}.csv")
    fig = Figure(figsize=(8, 4), layout="constrained")
    for ax, metric, title in zip(fig.subplots(1, 2),
                                 ["target_recall", "one_step_false_stop"],
                                 ["Correct STOP at target", "False STOP one step away"]):
        scores = region[metric].unstack("arm")[["pair", "triplet"]] * 100
        ax.plot([0, 1], scores.T.to_numpy(), color="0.68", alpha=0.5, linewidth=0.8)
        mean = scores.mean()
        ax.plot([0, 1], mean, "o-", color="#075b89", linewidth=3)
        for i, value in enumerate(mean):
            ax.annotate(f"{value:.1f}%", (i, value), xytext=(0, 8),
                        textcoords="offset points", ha="center", color="#07486e")
        ax.set(xticks=[0, 1], xticklabels=["Pair", "Triplet"], xlim=(-0.25, 1.25),
               ylim=(-4, 108), ylabel="Observations (%)", title=title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Held-out regions · {len(seeds)} seed(s)\nEach gray line is one region; blue is the region average.")
    fig.savefig(root / f"stop_comparison_{suffix}.png", dpi=150)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    summarize(args.root, args.seeds)
