"""Task 01, step 2: what each scalar metric can detect on the recorded grid.

    python scripts/04_detectability.py

Uses results/01_metric_audit/metric_table.csv. No model is trained, so all 40
regions are used and the numbers are descriptive.

A. Centerline sweeps: with the other two controls at the expert setting, where
   along each axis is the metric best, and how far is that from the expert setting?
B. Stop test: is the expert frame better than each neighbour one step away, on one
   axis (6 neighbours), two axes (12) and three axes (8)?
C. Invalid outputs per metric.

Only scalars with a sharpness direction declared in advance are tested here.
The 12 sector magnitudes have no universal direction and are left to step 3.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, metrics  # noqa: E402

# Declared before looking at any result: +1 means larger is sharper.
DIRECTION = {
    "tenengrad": +1, "polar_total": +1, "steer_lmin_s2": +1, "HFsum": +1, "SC": +1,
    "FRCres": -1, "FRCsum": +1, "HFsum_r01": +1, "SC_r01": +1,
}
AXES = ("iz", "ix", "iy")


def centerline(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for vol, g in df.groupby("volume"):
        for axis in AXES:
            others = [a for a in AXES if a != axis]
            line = g[(g[others[0]] == 0) & (g[others[1]] == 0)].sort_values(axis)
            for name, sign in DIRECTION.items():
                score = sign * line[name].to_numpy(float)
                pos = line[axis].to_numpy(int)
                if not np.all(np.isfinite(score)):
                    rows.append({"volume": vol, "axis": axis, "metric": name, "invalid": True})
                    continue
                best = pos[score == score.max()]
                rows.append({"volume": vol, "axis": axis, "metric": name, "invalid": False,
                             "n_tied": len(best), "dist_min": int(np.abs(best).min()),
                             "dist_max": int(np.abs(best).max())})
    return pd.DataFrame(rows)


def stop_test(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for vol, g in df.groupby("volume"):
        at = {(r.iz, r.ix, r.iy): r for r in g.itertuples()}
        centre = at[(0, 0, 0)]
        for off in itertools.product((-1, 0, 1), repeat=3):
            n_axes = sum(o != 0 for o in off)
            if n_axes == 0:
                continue
            nb = at[off]
            for name, sign in DIRECTION.items():
                c, n = sign * getattr(centre, name), sign * getattr(nb, name)
                if not (np.isfinite(c) and np.isfinite(n)):
                    outcome = "invalid"
                else:
                    outcome = "win" if c > n else ("tie" if c == n else "loss")
                rows.append({"volume": vol, "offset": str(off), "n_axes": n_axes,
                             "axis": AXES[[i for i, o in enumerate(off) if o][0]] if n_axes == 1 else "mixed",
                             "metric": name, "outcome": outcome})
    return pd.DataFrame(rows)


def main() -> int:
    df = pd.read_csv(data.TABLE)
    out = data.RESULTS
    n_vol = df["volume"].nunique()
    print(f"{len(df)} frames, {n_vol} regions")

    # C. invalid outputs
    inv = []
    for name in metrics.ALL_OUTPUTS:
        v = df[name].to_numpy(float)
        inv.append({"output": name, "n_frames": len(v), "n_nonfinite": int((~np.isfinite(v)).sum()),
                    "n_nonpositive": int((v[np.isfinite(v)] <= 0).sum())})
    inv_df = pd.DataFrame(inv)
    no_cut = int((df["FRCres"] == metrics.FRC_NO_CUTOFF).sum())
    n_exc = int(df["errors"].fillna("").astype(str).str.len().gt(0).sum())
    inv_df.to_csv(out / "invalid_outputs.csv", index=False)
    print("\nC. Invalid outputs")
    print(inv_df[inv_df[["n_nonfinite", "n_nonpositive"]].sum(axis=1) > 0].to_string(index=False)
          if (inv_df[["n_nonfinite", "n_nonpositive"]].sum(axis=1) > 0).any() else "  none non-finite or non-positive")
    print(f"  frames with an upstream exception: {n_exc}")
    print(f"  frames where the FRC curve never drops below 1/7 (FRCres = {metrics.FRC_NO_CUTOFF}): "
          f"{no_cut} of {len(df)} ({100 * no_cut / len(df):.1f}%)")
    per_vol = df.assign(no_cut=df["FRCres"] == metrics.FRC_NO_CUTOFF).groupby("volume")["no_cut"].mean()
    print(f"  regions with any such frame: {(per_vol > 0).sum()} of {n_vol}; "
          f"worst region {per_vol.idxmax()} ({100 * per_vol.max():.1f}% of its frames)")
    centre_no_cut = int((df[(df.iz == 0) & (df.ix == 0) & (df.iy == 0)]["FRCres"] == metrics.FRC_NO_CUTOFF).sum())
    print(f"  expert frames with no FRC cut-off: {centre_no_cut} of {n_vol}")

    # A. centerline
    cl = centerline(df)
    cl.to_csv(out / "centerline_per_region.csv", index=False)
    valid = cl[~cl["invalid"]]
    summ = (valid.assign(hit_unique=(valid.dist_max == 0), hit_with_ties=(valid.dist_min == 0),
                         tied=(valid.n_tied > 1))
            .groupby(["metric", "axis"])
            .agg(regions=("volume", "size"), hit_unique=("hit_unique", "sum"),
                 hit_with_ties=("hit_with_ties", "sum"), tied=("tied", "sum"),
                 mean_dist=("dist_max", "mean"), max_dist=("dist_max", "max")).reset_index())
    summ.to_csv(out / "centerline_summary.csv", index=False)
    print(f"\nA. Centerline sweeps: regions (of {n_vol}) whose best value is uniquely at the expert setting")
    piv = summ.pivot(index="metric", columns="axis", values="hit_unique")[list(AXES)]
    piv["mean_dist_all_axes"] = summ.groupby("metric")["mean_dist"].mean()
    piv["ties"] = summ.groupby("metric")["tied"].sum()
    print(piv.loc[list(DIRECTION)].to_string(float_format=lambda x: f"{x:.2f}"))

    # B. stop test
    st = stop_test(df)
    st.to_csv(out / "stop_test_per_region.csv", index=False)
    print("\nB. Stop test: expert frame strictly better than a neighbour one step away (wins / comparisons)")
    lines = []
    for name in DIRECTION:
        s = st[st.metric == name]
        row = {"metric": name}
        for axis in AXES:
            a = s[(s.n_axes == 1) & (s.axis == axis)]
            row[f"{axis} (80)"] = int((a.outcome == "win").sum())
        for k, label in ((1, "one axis (240)"), (2, "two axes (480)"), (3, "three axes (320)")):
            a = s[s.n_axes == k]
            row[label] = int((a.outcome == "win").sum())
        one = s[s.n_axes == 1]
        row["ties+invalid"] = int(one.outcome.isin(["tie", "invalid"]).sum())
        beat_all = one.assign(win=one.outcome == "win").groupby("volume")["win"].all().sum()
        row["regions beating all 6 (40)"] = int(beat_all)
        lines.append(row)
    stop_df = pd.DataFrame(lines)
    stop_df.to_csv(out / "stop_test_summary.csv", index=False)
    print(stop_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
