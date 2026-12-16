"""Task 01, steps 3 and 4: correction direction from two frames one focus step apart.

    python scripts/05_direction.py

Each example is a pair (A, B) from one region with B = A + m * (one focus step),
m = +1 or -1. The target is the signed correction from B on each axis:
sign(-offset_B) in {-1, 0, +1}, with zero as its own class.

Protocol
--------
* Whole regions are split before any pair is built, using the five folds
  supplied with SEM-FASTGym (32 training regions, 8 held-out regions per fold).
* Metric selection uses grouped 4-fold cross-validation inside the 32 training
  regions. The 8 held-out regions are used once, for the test score.
* Every feature set is scored on identical pairs with the same classifier: one
  random forest per axis. Linear discriminant analysis is run as a sensitivity check.
* Scores are balanced accuracy per region, then summarised across regions.

Feature sets compare metric families, not controllers. Specimen grouping of
the regions has not been verified, so results are for held-out regions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, metrics  # noqa: E402

AXES = ("iz", "ix", "iy")
AXIS_NAMES = {"iz": "Z focus", "ix": "X stigmator", "iy": "Y stigmator"}
LOG_FLOOR = 1e-30

# --------------------------------------------------------------------------- #
# Per-image features. Upstream outputs enter as logs (positive magnitudes) or raw
# (FRC). The six sector contrasts are OUR derived features, not upstream outputs.
# --------------------------------------------------------------------------- #

def image_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    f = pd.DataFrame(index=df.index)
    fam: dict[str, list[str]] = {}

    def log(name: str) -> pd.Series:
        return np.log(df[name].astype(float).clip(lower=LOG_FLOOR))

    for family, out in (("core1_tenengrad", "tenengrad"), ("core2_polar_total", "polar_total"),
                        ("core3_steer_lmin", "steer_lmin_s2"), ("core5_HFsum", "HFsum"), ("core6_SC", "SC")):
        f[f"log_{out}"] = log(out)
        fam[family] = [f"log_{out}"]
    cols = []
    for name in metrics.SECTOR_NAMES:
        f[f"log_{name}"] = log(name)
        cols.append(f"log_{name}")
    for b in range(3):  # derived: opposing-sector contrasts per band
        f[f"contrast_0_90_b{b}"] = f[f"log_polar_s0_b{b}"] - f[f"log_polar_s2_b{b}"]
        f[f"contrast_45_135_b{b}"] = f[f"log_polar_s1_b{b}"] - f[f"log_polar_s3_b{b}"]
        cols += [f"contrast_0_90_b{b}", f"contrast_45_135_b{b}"]
    fam["core4_sectors"] = cols
    f["FRCres"] = df["FRCres"].astype(float)
    f["FRCsum"] = df["FRCsum"].astype(float)
    fam["add7_FRCres"], fam["add8_FRCsum"] = ["FRCres"], ["FRCsum"]
    return f.replace([np.inf, -np.inf], np.nan), fam


def build_pairs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Index arrays for all ordered pairs one focus step apart, built region by region."""
    ia, ib, m, region, y, dist = [], [], [], [], [], []
    for vol, g in df.groupby("volume"):
        at = {(r.iz, r.ix, r.iy): i for i, r in zip(g.index, g.itertuples())}
        for (iz, ix, iy), b in at.items():
            for move in (+1, -1):
                a = at.get((iz - move, ix, iy))
                if a is None:
                    continue
                ia.append(a); ib.append(b); m.append(move); region.append(vol)
                y.append([-np.sign(iz), -np.sign(ix), -np.sign(iy)])
                dist.append(abs(iz) + abs(ix) + abs(iy))
    return {"a": np.array(ia), "b": np.array(ib), "m": np.array(m, float), "region": np.array(region),
            "y": np.array(y, int), "dist_b": np.array(dist)}


def design(F: np.ndarray, cols: list[int], pairs: dict, idx: np.ndarray) -> np.ndarray:
    """Values at B, change per +1 focus step (B minus A, times the move sign), and the move sign."""
    fb = F[pairs["b"][idx]][:, cols]
    fa = F[pairs["a"][idx]][:, cols]
    mv = pairs["m"][idx][:, None]
    return np.hstack([fb, (fb - fa) * mv, mv])


def make_model(kind: str, seed: int):
    if kind == "forest":
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=seed)
        return make_pipeline(SimpleImputer(strategy="median"), clf)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearDiscriminantAnalysis())


def fit_predict(kind, seed, F, cols, pairs, tr, te) -> np.ndarray:
    Xtr, Xte = design(F, cols, pairs, tr), design(F, cols, pairs, te)
    pred = np.zeros((len(te), 3), int)
    for k in range(3):
        model = make_model(kind, seed)
        model.fit(Xtr, pairs["y"][tr, k])
        pred[:, k] = model.predict(Xte)
    return pred


def per_region_scores(pairs, idx, pred) -> list[dict]:
    rows = []
    reg = pairs["region"][idx]
    for r in np.unique(reg):
        sel = reg == r
        yt, yp, d = pairs["y"][idx][sel], pred[sel], pairs["dist_b"][idx][sel]
        for k, axis in enumerate(AXES):
            nz = yt[:, k] != 0
            rows.append({
                "region": r, "axis": axis,
                "balanced_accuracy": balanced_accuracy_score(yt[:, k], yp[:, k]),
                "zero_recall": float(np.mean(yp[~nz, k] == 0)),
                "sign_correct": float(np.mean(yp[nz, k] == yt[nz, k])),
                "sign_opposite": float(np.mean(yp[nz, k] == -yt[nz, k])),
            })
        stop = np.all(yp == 0, axis=1)
        rows.append({"region": r, "axis": "stop",
                     "n_centre": int((d == 0).sum()), "true_stop": float(stop[d == 0].mean()),
                     "n_one_step": int((d == 1).sum()), "false_stop_one_step": float(stop[d == 1].mean()),
                     "n_other": int((d > 1).sum()), "false_stop_farther": float(stop[d > 1].mean())})
    return rows


def boot_ci(x: np.ndarray, n=10000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sector_transfer(feat: pd.DataFrame, df: pd.DataFrame, pairs: dict) -> pd.DataFrame:
    """Does the change in sector contrast after a focus step map to the stigmator offsets the same way in every region?"""
    c0 = feat[[f"contrast_0_90_b{b}" for b in range(3)]].mean(axis=1).to_numpy()
    c45 = feat[[f"contrast_45_135_b{b}" for b in range(3)]].mean(axis=1).to_numpy()
    d0 = (c0[pairs["b"]] - c0[pairs["a"]]) * pairs["m"]
    d45 = (c45[pairs["b"]] - c45[pairs["a"]]) * pairs["m"]
    ix = df["ix"].to_numpy()[pairs["b"]].astype(float)
    iy = df["iy"].to_numpy()[pairs["b"]].astype(float)
    rows = []
    for r in np.unique(pairs["region"]):
        s = pairs["region"] == r
        X = np.column_stack([np.ones(s.sum()), ix[s], iy[s]])
        Y = np.column_stack([d0[s], d45[s]])
        coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ coef
        r2 = 1 - resid.var(axis=0) / Y.var(axis=0)
        centre = df[(df.volume == r) & (df.iz == 0) & (df.ix == 0) & (df.iy == 0)].index[0]
        rows.append({"region": r, "w_d0_ix": coef[1, 0], "w_d0_iy": coef[2, 0], "w_d45_ix": coef[1, 1],
                     "w_d45_iy": coef[2, 1], "b_d0": coef[0, 0], "b_d45": coef[0, 1],
                     "r2_d0": r2[0], "r2_d45": r2[1],
                     "static_c0_expert": c0[centre], "static_c45_expert": c45[centre]})
    out = pd.DataFrame(rows)
    W = out[["w_d0_ix", "w_d0_iy", "w_d45_ix", "w_d45_iy"]].to_numpy()
    cos = []
    for i in range(len(W)):
        other = np.delete(W, i, axis=0).mean(axis=0)
        cos.append(float(W[i] @ other / (np.linalg.norm(W[i]) * np.linalg.norm(other) + 1e-30)))
    out["cosine_to_other_regions"] = cos
    out["slope_norm"] = np.linalg.norm(W, axis=1)
    out["intercept_norm"] = np.linalg.norm(out[["b_d0", "b_d45"]].to_numpy(), axis=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    t_start = time.perf_counter()

    df = pd.read_csv(data.TABLE)
    feat, fam = image_features(df)
    F = feat.to_numpy(float)
    col = {c: i for i, c in enumerate(feat.columns)}
    pairs = build_pairs(df)
    n_pairs = len(pairs["a"])
    print(f"{len(df)} frames, {df.volume.nunique()} regions, {n_pairs} ordered focus-step pairs")
    bad_rows = int((~np.isfinite(F)).any(axis=1).sum())
    print(f"frames with a non-finite feature (median-imputed inside each training fold): {bad_rows}")
    cls = pairs["y"]
    for k, axis in enumerate(AXES):
        print(f"  {AXIS_NAMES[axis]:12s} class share  -1: {np.mean(cls[:, k] == -1):.3f}   "
              f"0: {np.mean(cls[:, k] == 0):.3f}   +1: {np.mean(cls[:, k] == 1):.3f}")

    six = list(metrics.SIX)
    main_sets = {
        "PPO2": ["core3_steer_lmin", "core2_polar_total"],
        "SIX": six,
        "SIX+FRCres": six + ["add7_FRCres"],
        "SIX+FRCsum": six + ["add8_FRCsum"],
        "EIGHT": six + ["add7_FRCres", "add8_FRCsum"],
    }
    ablation_sets = {f"only {k}": [k] for k in fam}
    ablation_sets["SIX without sectors"] = [k for k in six if k != "core4_sectors"]
    for k in six:
        ablation_sets[f"SIX without {k}"] = [x for x in six if x != k]

    def cols_of(families):
        return [col[c] for f_ in families for c in fam[f_]]

    folds = data.load_folds()
    rows, val_rows = [], []

    def run(name, families, kind, seed, with_validation):
        c = cols_of(families)
        for fold in folds:
            tr = np.flatnonzero(np.isin(pairs["region"], fold["train"]))
            te = np.flatnonzero(np.isin(pairs["region"], fold["val"]))
            if with_validation:
                gkf = GroupKFold(n_splits=4)
                for itr, iva in gkf.split(tr, groups=pairs["region"][tr]):
                    pv = fit_predict(kind, seed, F, c, pairs, tr[itr], tr[iva])
                    for r in per_region_scores(pairs, tr[iva], pv):
                        val_rows.append({"feature_set": name, "model": kind, "seed": seed,
                                         "outer_fold": fold["fold"], **r})
            pred = fit_predict(kind, seed, F, c, pairs, tr, te)
            for r in per_region_scores(pairs, te, pred):
                rows.append({"feature_set": name, "model": kind, "seed": seed, "fold": fold["fold"],
                             "n_features_per_image": len(c), **r})
        print(f"  done {name:28s} {kind:6s} seed {seed}   [{time.perf_counter() - t_start:6.0f} s]", flush=True)

    for name, families in main_sets.items():
        run(name, families, "forest", args.seeds[0], with_validation=True)
    for seed in args.seeds[1:]:
        for name, families in main_sets.items():
            run(name, families, "forest", seed, with_validation=False)
    for name, families in main_sets.items():
        run(name, families, "lda", 0, with_validation=False)
    if not args.skip_ablation:
        for name, families in ablation_sets.items():
            run(name, families, "forest", args.seeds[0], with_validation=False)

    res = pd.DataFrame(rows)
    val = pd.DataFrame(val_rows)
    out = data.RESULTS
    res.to_csv(out / "direction_test_per_region.csv", index=False)
    val.to_csv(out / "direction_validation_per_region.csv", index=False)

    acc = res[res.axis != "stop"]
    stop = res[res.axis == "stop"]

    def table(frame, model, seed):
        t = (frame[(frame.model == model) & (frame.seed == seed)]
             .groupby(["feature_set", "axis"])["balanced_accuracy"].mean().unstack()[list(AXES)])
        t["mean"] = t.mean(axis=1)
        return t

    s0 = args.seeds[0]
    order = list(main_sets)
    print("\nValidation (grouped CV inside training regions), balanced accuracy, forest, seed", s0)
    vt = table(val[val.axis != "stop"], "forest", s0).loc[order]
    print(vt.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\nHeld-out test regions, balanced accuracy (chance 0.333), forest, seed", s0)
    tt = table(acc, "forest", s0)
    print(tt.loc[order].to_string(float_format=lambda x: f"{x:.3f}"))

    summary = []
    for name in res.feature_set.unique():
        for model in res.model.unique():
            sub = acc[(acc.feature_set == name) & (acc.model == model)]
            if sub.empty:
                continue
            for seed in sorted(sub.seed.unique()):
                s = sub[sub.seed == seed]
                row = {"feature_set": name, "model": model, "seed": seed,
                       "n_features_per_image": int(s.n_features_per_image.iloc[0])}
                for axis in AXES:
                    a = s[s.axis == axis]
                    row[f"bal_acc_{axis}"] = a.balanced_accuracy.mean()
                    row[f"sd_regions_{axis}"] = a.balanced_accuracy.std()
                    row[f"sign_opposite_{axis}"] = a.sign_opposite.mean()
                    row[f"zero_recall_{axis}"] = a.zero_recall.mean()
                row["bal_acc_mean"] = s.groupby("region").balanced_accuracy.mean().mean()
                st = stop[(stop.feature_set == name) & (stop.model == model) & (stop.seed == seed)]
                row["true_stop_at_expert"] = np.average(st.true_stop, weights=st.n_centre)
                row["false_stop_one_step"] = np.average(st.false_stop_one_step, weights=st.n_one_step)
                row["false_stop_farther"] = np.average(st.false_stop_farther, weights=st.n_other)
                summary.append(row)
    summ = pd.DataFrame(summary)
    summ.to_csv(out / "direction_summary.csv", index=False)

    print("\nPaired difference from SIX on held-out regions (mean over the three axes, per region), forest")
    diffs = []
    for seed in args.seeds:
        base = (acc[(acc.feature_set == "SIX") & (acc.model == "forest") & (acc.seed == seed)]
                .groupby("region").balanced_accuracy.mean())
        for name in order:
            if name == "SIX":
                continue
            other = (acc[(acc.feature_set == name) & (acc.model == "forest") & (acc.seed == seed)]
                     .groupby("region").balanced_accuracy.mean())
            d = (other - base).to_numpy()
            lo, hi = boot_ci(d)
            diffs.append({"feature_set": name, "seed": seed, "mean_diff": d.mean(), "ci_low": lo, "ci_high": hi,
                          "regions_better": int((d > 0).sum()), "regions_worse": int((d < 0).sum())})
    dd = pd.DataFrame(diffs)
    dd.to_csv(out / "direction_paired_vs_six.csv", index=False)
    print(dd.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    print("\nStop decision from the three axis classifiers (all three predict zero), held-out regions, forest, seed", s0)
    ss = summ[(summ.model == "forest") & (summ.seed == s0)].set_index("feature_set").loc[order]
    print(ss[["true_stop_at_expert", "false_stop_one_step", "false_stop_farther"]]
          .to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nSign errors: share of non-zero corrections predicted with the opposite sign, forest, seed", s0)
    print(ss[[f"sign_opposite_{a}" for a in AXES]].to_string(float_format=lambda x: f"{x:.3f}"))

    print("\nLinear discriminant analysis (sensitivity), held-out regions")
    print(table(acc, "lda", 0).loc[order].to_string(float_format=lambda x: f"{x:.3f}"))

    if not args.skip_ablation:
        print("\nAblations, held-out regions, forest, seed", s0)
        print(tt.loc[list(ablation_sets)].to_string(float_format=lambda x: f"{x:.3f}"))

    tr = sector_transfer(feat, df, pairs)
    tr.to_csv(out / "sector_transfer_per_region.csv", index=False)
    print("\nSector-contrast transfer: per-region linear map from stigmator offsets to the change in contrast after a focus step")
    print(f"  cosine between a region's map and the mean map of the other 39: median {tr.cosine_to_other_regions.median():.2f}, "
          f"above 0.5 in {(tr.cosine_to_other_regions > 0.5).sum()} of {len(tr)}, below 0 in {(tr.cosine_to_other_regions < 0).sum()}")
    print(f"  variance of the contrast change explained by the stigmator offsets (R2): "
          f"0/90 median {tr.r2_d0.median():.2f}, 45/135 median {tr.r2_d45.median():.2f}")
    ratio = tr.intercept_norm / tr.slope_norm
    print(f"  offset at zero stigmator error, in units of one stigmator step: median {ratio.median():.2f}, "
          f"above 1 step in {(ratio > 1).sum()} of {len(tr)} regions")
    c = np.corrcoef(tr.b_d0, tr.static_c0_expert)[0, 1]
    c2 = np.corrcoef(tr.b_d45, tr.static_c45_expert)[0, 1]
    print(f"  correlation of that offset with the specimen's own contrast in the expert frame: "
          f"0/90 r = {c:+.2f}, 45/135 r = {c2:+.2f}")

    (out / "direction_run.json").write_text(json.dumps({
        "pairs": int(n_pairs), "seeds": args.seeds, "classifier": "RandomForest(200 trees, min_samples_leaf=3, balanced_subsample)",
        "elapsed_s": time.perf_counter() - t_start}, indent=2), encoding="utf-8")
    print(f"\nelapsed {time.perf_counter() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
