"""Task 01, exploratory follow-up to a specific failure: the high-frequency sum at its default threshold.

    python scripts/06_hfsum_threshold.py

Calls the same upstream function, ``image_class.Image.high_frequency_sum``, with its
``threshold`` argument varied. Only the default (3/8) is the published setting; the
other values are a labelled project-specific adaptation. Uses centerline frames only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mic3 import data, metrics, upstream  # noqa: E402

AXES = ("iz", "ix", "iy")
# Radius in spectrum pixels = threshold * 388. 146 is the default; 63 and 29 are band edges
# of the SEM-FASTGym polar features; 97 is half of Nyquist.
THRESHOLDS = {"3/8 (default, radius 146)": 3 / 8, "radius 97": 97 / 388, "radius 63": 63 / 388, "radius 29": 29 / 388}


def main() -> int:
    Image = upstream.load_mmsim().Image
    rows = []
    for vol in data.volume_ids():
        for r in data.read_labels(vol):
            if sum(r[a] != 0 for a in AXES) > 1:
                continue  # centerline frames only
            f = metrics.mmsim_input(metrics.load_frame(data.frame_path(vol, r["filename"])))
            rows.append({**r, **{k: Image(f).high_frequency_sum(threshold=t) for k, t in THRESHOLDS.items()}})
    df = pd.DataFrame(rows)
    out = []
    for name in THRESHOLDS:
        rec = {"threshold": name}
        wins = 0
        for axis in AXES:
            others = [a for a in AXES if a != axis]
            hits = 0
            for vol, g in df.groupby("volume"):
                line = g[(g[others[0]] == 0) & (g[others[1]] == 0)].sort_values(axis)
                v, pos = line[name].to_numpy(), line[axis].to_numpy()
                hits += int(np.abs(pos[v == v.max()]).max() == 0)
                c = v[pos == 0][0]
                wins += int(c > v[pos == -1][0]) + int(c > v[pos == 1][0])
            rec[f"centerline hits {axis} (40)"] = hits
        rec["stop wins, one axis (240)"] = wins
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(data.RESULTS / "hfsum_threshold.csv", index=False)
    print(f"{len(df)} centerline frames from {df.volume.nunique()} regions")
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
