"""Compare saved held-out focus observations; never changes the deployed thresholds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def compare(run):
    keys = ["volume", "filename", "iz", "ix", "iy", "flank_dz", "flank_dx", "flank_dy"]
    first_keys = None
    by_region, curves = [], []
    for arm in ("pair", "triplet"):
        df = pd.read_csv(run / f"{arm}_test" / "predictions.csv.gz")
        if df.duplicated(keys).any():
            raise ValueError(f"Duplicate observation in {arm}")
        if first_keys is not None and not df[keys].equals(first_keys):
            raise ValueError("Arms do not share the same ordered observations")
        first_keys = df[keys]
        for volume, g in df.groupby("volume"):
            truth = -g[["iz", "ix", "iy"]].to_numpy()
            pred = g[["pred_z", "pred_x", "pred_y"]].to_numpy()
            distance = np.abs(truth).sum(axis=1)
            near = distance <= 1
            row = {"arm": arm, "volume": volume,
                   "auc_target_vs_six_neighbors": roc_auc_score(
                       distance[near] == 0, g.stop_score.to_numpy()[near])}
            for axis, name in enumerate(("z", "x", "y")):
                row[f"{name}_offset_exact"] = (truth[:, axis] == pred[:, axis]).mean()
            by_region.append(row)
        near_df = df.loc[df[["iz", "ix", "iy"]].abs().sum(axis=1) <= 1].copy()
        near_df["target"] = near_df[["iz", "ix", "iy"]].eq(0).all(axis=1)
        # Weight regions equally within each class even if observations differ in count.
        weight = 1 / near_df.groupby(["volume", "target"]).target.transform("size")
        fpr, recall, threshold = roc_curve(near_df.target, near_df.stop_score,
                                           sample_weight=weight, drop_intermediate=False)
        curves.append(pd.DataFrame({"arm": arm, "threshold": threshold,
                                    "one_step_false_stop": fpr, "target_recall": recall}))
    pd.DataFrame(by_region).to_csv(run / "paired_diagnostics.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(run / "heldout_score_curves.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    compare(parser.parse_args().run)
