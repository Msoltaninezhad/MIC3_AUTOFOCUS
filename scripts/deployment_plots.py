"""All-40 PPO plotting helpers from SEM-FASTGym 1.0, used by train_deploy_model.py."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CATEGORIES = ("success", "within_1", "wrong_spot", "never_terminate", "left_area")
CATEGORY_COLOR = {
    "success": "#1f6fb4",
    "within_1": "#8fc2e8",
    "wrong_spot": "#f08c2e",
    "never_terminate": "#d62728",
    "left_area": "#8e8e8e",
}
CATEGORY_LABEL = {
    "success": "success (exact optimum)",
    "within_1": "stopped within 1 step",
    "wrong_spot": "stopped >= 2 steps away",
    "never_terminate": "never terminates",
    "left_area": "out of bounds",
}

REPO = Path(__file__).resolve().parents[1]


def short_label(vol_id: str) -> str:
    return vol_id.replace("vol_", "v")


def categorize(row: dict) -> str:
    if row["outcome"] == "success":
        return "success"
    if row["outcome"] == "truncated":
        return "never_terminate"
    if row["outcome"] == "left_area":
        return "left_area"
    return "within_1" if int(row["final_distance"]) == 1 else "wrong_spot"


def load_val_fractions(
    run_dir: Path, eval_name: str = "eval_val_final.csv"
) -> dict[str, dict[str, float]]:
    path = run_dir / eval_name
    if not path.is_file():
        return {}
    by_grid: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_grid[row["grid_id"]].append(row)
    out: dict[str, dict[str, float]] = {}
    for gid, rows in by_grid.items():
        counts = {c: 0 for c in CATEGORIES}
        for row in rows:
            counts[categorize(row)] += 1
        out[gid] = {c: counts[c] / len(rows) for c in CATEGORIES}
        out[gid]["n_starts"] = len(rows)
        out[gid]["mean_final_distance"] = float(np.mean([int(r["final_distance"]) for r in rows]))
    return out


def fig_per_grid(
    folds: list[dict],
    out_path: Path,
    *,
    dpi: int = 160,
    eval_name: str = "eval_val_final.csv",
    ylabel: str = "fraction of held-out episodes",
    title: str | None = None,
    summary_line: str | None = None,
) -> dict[str, float]:
    """Draw the five-panel stacked outcome bar figure."""
    widths = [max(len(f["val"]), 1) for f in folds]
    total_bars = sum(widths)
    fig_w = max(14.0, 0.48 * total_bars + 2.5)
    fig, axes = plt.subplots(
        1,
        len(folds),
        figsize=(fig_w, 5.2),
        sharey=True,
        gridspec_kw={"width_ratios": widths, "wspace": 0.12},
    )
    if len(folds) == 1:
        axes = [axes]

    all_success: dict[str, float] = {}
    used_left_area = False

    for ax_i, (ax, f) in enumerate(zip(axes, folds)):
        fr = load_val_fractions(Path(f["run_dir"]), eval_name)
        gids = list(f["val"])
        xs = np.arange(len(gids))
        bottom = np.zeros(len(gids), dtype=np.float64)
        for cat in CATEGORIES:
            vals = np.array([fr.get(g, {}).get(cat, 0.0) for g in gids], dtype=np.float64)
            if cat == "left_area" and np.any(vals > 0):
                used_left_area = True
            ax.bar(
                xs,
                vals,
                bottom=bottom,
                width=0.72,
                color=CATEGORY_COLOR[cat],
                edgecolor="white",
                linewidth=0.5,
                label=CATEGORY_LABEL[cat] if ax_i == 0 else None,
            )
            bottom += vals
        fold_succ = []
        for x, g in zip(xs, gids):
            s = fr.get(g, {}).get("success", 0.0)
            fold_succ.append(s)
            all_success[g] = s
            ax.text(x, 1.015, f"{s:.2f}", ha="center", va="bottom", fontsize=8.0, color="#222222")
        fold_macro = float(np.mean(fold_succ)) if fold_succ else 0.0
        ax.set_title(f"Fold {f['fold']} (macro {fold_macro:.3f})", fontsize=10.5, pad=18)
        ax.set_xticks(xs)
        ax.set_xticklabels([short_label(g) for g in gids], fontsize=8.5)
        ax.set_ylim(0.0, 1.12)
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax_i == 0:
            ax.set_ylabel(ylabel, fontsize=10.5)

    cats = CATEGORIES if used_left_area else CATEGORIES[:-1]
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=CATEGORY_COLOR[c], edgecolor="white") for c in cats
    ]
    labels = [CATEGORY_LABEL[c] for c in cats]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(cats),
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, -0.02),
    )

    overall = float(np.mean(list(all_success.values()))) if all_success else 0.0
    head = title or f"SEM-FASTGym 5-fold held-out outcomes (macro success {overall:.3f})"
    if summary_line:
        head = f"{head}\n{summary_line}"
    fig.suptitle(head, fontsize=11.5, y=1.02)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return all_success


def load_train_episodes(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = run_dir / "train_episodes.csv"
    if not path.is_file():
        return np.array([]), np.array([])
    steps, ok = [], []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            steps.append(int(row["timesteps"]))
            ok.append(1.0 if row["outcome"] == "success" else 0.0)
    return np.asarray(steps, dtype=np.float64), np.asarray(ok, dtype=np.float64)


def rolling(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    w = max(1, min(window, values.size))
    cs = np.cumsum(np.insert(values, 0, 0.0))
    out = np.empty_like(values)
    for i in range(values.size):
        lo = max(0, i + 1 - w)
        out[i] = (cs[i + 1] - cs[lo]) / (i + 1 - lo)
    return out
