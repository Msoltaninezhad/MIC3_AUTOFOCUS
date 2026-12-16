"""Task 01: per-family runtime on real frames, after warm-up, single process.

    python scripts/03_runtime.py --frames 300

Times each upstream call on its own, including the input preparation that call
needs. Disk read and PNG decode are reported separately. Writes
results/01_metric_audit/runtime.csv.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, metrics, upstream  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import cv2

    print(upstream.describe())
    print(f"OpenCV threads: {cv2.getNumThreads()}  (single Python process)")
    rng = np.random.default_rng(args.seed)
    tasks = [row for vol in data.volume_ids() for row in data.read_labels(vol)]
    picks = [tasks[i] for i in rng.choice(len(tasks), size=args.frames + args.warmup, replace=False)]

    steps = {
        "disk_read_and_decode": None,  # filled below
        "core1 tenengrad  [tables.scalar_measures, whole call]": lambda im: metrics.fastgym_tenengrad(im),
        "core2-4 one polar call [lmin + 12 sectors + total]": lambda im: metrics.fastgym_polar(im),
        "released PPO pair call [lmin + total]": lambda im: metrics.fastgym_released_pair(im),
        "mmsim input [float32 / max]": lambda im: metrics.mmsim_input(im),
        "core5 HFsum [incl. input prep]": lambda im: metrics.mmsim_hfsum(metrics.mmsim_input(im)),
        "core6 SC [incl. input prep]": lambda im: metrics.mmsim_sc(metrics.mmsim_input(im)),
        "add7+8 FRC [one call, incl. input prep]": lambda im: metrics.mmsim_frc(metrics.mmsim_input(im)),
    }
    times: dict[str, list[float]] = {k: [] for k in steps}
    for i, t in enumerate(picks):
        path = data.frame_path(t["volume"], t["filename"])
        t0 = time.perf_counter()
        img = metrics.load_frame(path)
        t_io = time.perf_counter() - t0
        measured = {"disk_read_and_decode": t_io}
        for name, fn in steps.items():
            if fn is None:
                continue
            t0 = time.perf_counter()
            fn(img)
            measured[name] = time.perf_counter() - t0
        if i >= args.warmup:
            for k, v in measured.items():
                times[k].append(v * 1e3)

    def stats(xs):
        xs = sorted(xs)
        return statistics.median(xs), statistics.fmean(xs), xs[int(0.95 * (len(xs) - 1))]

    rows = []
    print(f"\n{'step':52s} {'median_ms':>10s} {'mean_ms':>9s} {'p95_ms':>8s}")
    for k, xs in times.items():
        med, mean, p95 = stats(xs)
        rows.append({"step": k, "median_ms": med, "mean_ms": mean, "p95_ms": p95, "n": len(xs)})
        print(f"{k:52s} {med:10.2f} {mean:9.2f} {p95:8.2f}")

    six_keys = [k for k in times if k.startswith(("core1", "core2-4", "core5", "core6"))]
    eight_keys = six_keys + [k for k in times if k.startswith("add7+8")]
    ppo_keys = [k for k in times if k.startswith("released")]
    for label, keys in (("PPO pair (2 outputs)", ppo_keys), ("six families", six_keys), ("eight families", eight_keys)):
        per_frame = [sum(times[k][i] for k in keys) for i in range(len(times[keys[0]]))]
        med, mean, p95 = stats(per_frame)
        rows.append({"step": f"TOTAL {label}", "median_ms": med, "mean_ms": mean, "p95_ms": p95, "n": len(per_frame)})
        print(f"{'TOTAL ' + label:52s} {med:10.2f} {mean:9.2f} {p95:8.2f}")

    out = data.RESULTS / "runtime.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{args.frames} frames after {args.warmup} warm-up frames -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
