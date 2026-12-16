"""Task 01: compute every named metric output for every SEM-FASTGym frame.

    python scripts/02_compute_metric_table.py --workers 20

Writes results/01_metric_audit/metric_table.csv (one row per frame: volume, filename,
iz, ix, iy, the upstream outputs, and any upstream exception text).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, metrics, upstream  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (testing)")
    ap.add_argument("--out", type=Path, default=data.TABLE)
    args = ap.parse_args()

    print(upstream.describe())
    upstream.verify("mmsim")
    upstream.verify("sem_fastgym")
    tasks = [row for vol in data.volume_ids() for row in data.read_labels(vol)]
    if args.limit:
        tasks = tasks[: args.limit]

    start = time.perf_counter()
    if args.workers <= 1:
        rows = [data.compute_row(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(data.compute_row, tasks, chunksize=64))
    elapsed = time.perf_counter() - start

    fields = ["volume", "filename", *data.LABELS, *metrics.ALL_OUTPUTS, "errors"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    n_err = sum(bool(r["errors"]) for r in rows)
    print(f"{len(rows)} frames, {len(metrics.ALL_OUTPUTS)} outputs each, {elapsed:.1f} s "
          f"with {args.workers} workers, {n_err} frames with upstream exceptions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
