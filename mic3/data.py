"""Dataset access for SEM-FASTGym: labels, folds, and the per-image metric table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from mic3 import metrics, upstream

LABELS = ("iz", "ix", "iy")
RESULTS = upstream.REPO_ROOT / "results" / "01_metric_audit"
TABLE = RESULTS / "metric_table.csv"


def volume_ids(data: Path | None = None) -> list[str]:
    data = data or upstream.data_dir()
    return sorted(p.name for p in data.glob("vol_*") if (p / "dataset_labels.csv").is_file())


def read_labels(volume: str, data: Path | None = None) -> list[dict]:
    """Rows of one volume's ``dataset_labels.csv``: filename and centred grid indices."""
    data = data or upstream.data_dir()
    rows = []
    with (data / volume / "dataset_labels.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"volume": volume, "filename": r["filename"],
                         **{k: int(float(r[k])) for k in LABELS}})
    return rows


def frame_path(volume: str, filename: str, data: Path | None = None) -> Path:
    return (data or upstream.data_dir()) / volume / filename


def frame_at(volume: str, offset: tuple[int, int, int], data: Path | None = None) -> Path:
    for r in read_labels(volume, data):
        if (r["iz"], r["ix"], r["iy"]) == tuple(offset):
            return frame_path(volume, r["filename"], data)
    raise KeyError(f"{volume}: no frame at offset {offset}")


def half_width(volume: str, data: Path | None = None) -> int:
    return max(r["iz"] for r in read_labels(volume, data))


def load_folds() -> list[dict]:
    """The five whole-region folds supplied with SEM-FASTGym (8 held-out regions each)."""
    plan = json.loads(upstream.folds_path().read_text(encoding="utf-8"))
    return [{"fold": int(f["fold"]), "val": list(f["val"]), "train": list(f["train"])} for f in plan["folds"]]


def compute_row(task: dict) -> dict:
    """Worker: all named metric outputs for one frame, with upstream exceptions recorded."""
    import cv2

    cv2.setNumThreads(1)
    img = metrics.load_frame(frame_path(task["volume"], task["filename"]))
    values, errors = metrics.compute_all(img)
    return {**task, **values, "errors": " | ".join(errors)}
