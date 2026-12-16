"""Source-parity checks: adapter outputs against direct calls to the pinned upstream code.

Every check runs on the same pixels. The "direct" side never goes through
``mic3.metrics``; it calls the upstream modules itself, by a different upstream
route where one exists (the released-controller entry point, the all-metrics
method, the upstream image loader).
"""

from __future__ import annotations

import math
import os
import tempfile
import warnings

import numpy as np

from mic3 import data, metrics, upstream

PARITY_VOLUMES = ("vol_01", "vol_16", "vol_14")  # one of each grid size: 7, 9, 11


def parity_offsets(h: int) -> dict[str, list[tuple[int, int, int]]]:
    return {
        "center": [(0, 0, 0)],
        "single_axis": [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                        (h, 0, 0), (0, -h, 0), (0, 0, h)],
        "mixed": [(1, 1, 0), (-1, 0, 1), (1, -1, 1), (-2, 2, -1), (h, -h, h)],
    }


def _diff(a: float, b: float) -> tuple[float, float]:
    """Absolute and relative difference; identical non-finite values count as equal."""
    if (isinstance(a, float) and isinstance(b, float) and not math.isfinite(a) and not math.isfinite(b)
            and (a == b or (math.isnan(a) and math.isnan(b)))):
        return 0.0, 0.0
    d = abs(a - b)
    return d, d / max(abs(a), abs(b), 1e-300)


def check_frame(volume: str, offset: tuple[int, int, int], kind: str) -> list[dict]:
    """All parity checks for one real frame. Returns one record per compared quantity."""
    fg, mm = upstream.load_fastgym(), upstream.load_mmsim()
    path = data.frame_at(volume, offset)
    recs: list[dict] = []

    def rec(check: str, name: str, adapter: float, direct: float) -> None:
        ad, rd = _diff(float(adapter), float(direct))
        recs.append({"volume": volume, "offset": str(offset), "kind": kind, "check": check, "output": name,
                     "adapter": float(adapter), "direct": float(direct), "abs_diff": ad, "rel_diff": rd,
                     "identical": bool(ad == 0.0)})

    # 1. Decoding: benchmark loader vs Pillow vs OpenCV unchanged-flag decode.
    import cv2
    from PIL import Image as PILImage

    img = metrics.load_frame(path)
    pil = np.array(PILImage.open(path))
    raw = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    rec("decode", "pillow_equals_benchmark_loader", float(pil.ndim == 2 and np.array_equal(pil, img)), 1.0)
    rec("decode", "opencv_unchanged_equals_loader", float(raw.ndim == 2 and np.array_equal(raw, img)), 1.0)
    rec("decode", "is_uint8_388x388", float(img.dtype == np.uint8 and img.shape == (388, 388)), 1.0)

    adapter, errors = metrics.compute_all(img)
    rec("exceptions", "n_upstream_exceptions", float(len(errors)), 0.0)

    # 2. Tenengrad: direct call of the upstream callable named in the task.
    rec("tenengrad", "tenengrad", adapter["tenengrad"], fg.tables.scalar_measures(img)["tenengrad"])

    # 3. Released controller inputs, through the documented entry point (total_only=True).
    released = fg.features.extract_observation(img)
    names = fg.features.DEFAULT_FEATURE_CONFIG.active_feature_names
    for n, v in zip(names, released):
        rec("released_controller_pair", n, adapter[n], float(v))

    # 4. Sector-band magnitudes: direct call with PolarConfig(total_only=False), selected by name.
    cfg = fg.features.PolarConfig(total_only=False)
    direct = dict(zip(cfg.feature_names, fg.features.fft_polar_features(img, polar=cfg)))
    for n in metrics.SECTOR_NAMES:
        rec("sectors", n, adapter[n], float(direct[n]))
    rec("sectors", "sum_of_12_equals_polar_total", sum(adapter[n] for n in metrics.SECTOR_NAMES),
        adapter["polar_total"])

    # 5. MMSim preprocessing: the upstream loader reading the same pixels from a TIFF.
    import tifffile

    with tempfile.TemporaryDirectory() as tmp:
        tifffile.imwrite(os.path.join(tmp, "frame.tif"), img)
        loaded, _, _ = mm.functions_mmsim.load_images(tmp + os.sep, ignore_bg=True)
    f = metrics.mmsim_input(img)
    rec("mmsim_preprocessing", "equals_upstream_load_images",
        float(loaded[0].dtype == f.dtype and np.array_equal(loaded[0], f)), 1.0)

    # 6. MMSim metrics: the upstream all-metrics method on the upstream-loaded image.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = mm.Image(loaded[0]).compute_no_reference_metrics()
    for n in ("HFsum", "SC", "FRCres", "FRCsum"):
        rec("mmsim_metrics", n, adapter[n], float(bank[n]))
    return recs


def run_parity() -> list[dict]:
    recs: list[dict] = []
    for vol in PARITY_VOLUMES:
        h = data.half_width(vol)
        for kind, offsets in parity_offsets(h).items():
            for off in offsets:
                recs.extend(check_frame(vol, off, kind))
    return recs


def flat_inputs() -> list[dict]:
    """Adapter and direct-upstream behaviour on constant images: values, non-finite outputs, exceptions."""
    fg, mm = upstream.load_fastgym(), upstream.load_mmsim()
    recs = []
    for label, value in (("all_zero", 0), ("constant_128", 128), ("constant_255", 255)):
        img = np.full((388, 388), value, dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            values, errors = metrics.compute_all(img)
        direct: dict[str, object] = {}
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for name, fn in (
                ("tenengrad", lambda: fg.tables.scalar_measures(img)["tenengrad"]),
                ("released_pair", lambda: list(map(float, fg.features.extract_observation(img)))),
                ("HFsum", lambda: mm.Image(metrics.mmsim_input(img)).high_frequency_sum()),
                ("SC", lambda: mm.Image(metrics.mmsim_input(img)).structural_complexity()),
                ("FRC", lambda: mm.Image(metrics.mmsim_input(img)).fourier_ring_correlation()),
            ):
                try:
                    direct[name] = fn()
                except Exception as exc:
                    direct[name] = f"{type(exc).__name__}: {exc}"
        for name, v in values.items():
            recs.append({"input": label, "output": name, "adapter_value": v,
                         "finite": bool(math.isfinite(v))})
        recs.append({"input": label, "output": "__adapter_exceptions__", "adapter_value": " | ".join(errors),
                     "finite": not errors})
        recs.append({"input": label, "output": "__direct_upstream__", "adapter_value": repr(direct),
                     "finite": True})
    return recs
