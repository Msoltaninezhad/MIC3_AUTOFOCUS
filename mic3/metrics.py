"""Named whole-image metric outputs, computed by the pinned upstream code.

This module contains no metric algorithm. Each function prepares the input the
way the upstream pipeline does and calls the upstream callable. Output names
are the upstream names.

Families (Task 01)
------------------
core1  tenengrad               SEM-FASTGym  baselines.tables.scalar_measures(img)["tenengrad"]
core2  polar_total             SEM-FASTGym  sem_fastgym.features.fft_polar_features
core3  steer_lmin_s2           SEM-FASTGym  same call
core4  polar_s{0..3}_b{0..2}   SEM-FASTGym  same call, PolarConfig(total_only=False)
core5  HFsum                   MMSim        image_class.Image.high_frequency_sum()
core6  SC                      MMSim        image_class.Image.structural_complexity()
add7   FRCres                  MMSim        image_class.Image.fourier_ring_correlation()[0]
add8   FRCsum                  MMSim        image_class.Image.fourier_ring_correlation()[1]

Sensitivity outputs (labelled, not part of any family set)
----------------------------------------------------------
HFsum_r01, SC_r01   the same MMSim calls after min-max rescaling to [0, 1], the
                    default of the 2024 MM-IQA script, instead of division by
                    the maximum, which is what the MMSim loader does.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np

from mic3 import upstream

SECTOR_NAMES = tuple(f"polar_s{s}_b{b}" for s in range(4) for b in range(3))

FAMILIES: dict[str, tuple[str, ...]] = {
    "core1_tenengrad": ("tenengrad",),
    "core2_polar_total": ("polar_total",),
    "core3_steer_lmin": ("steer_lmin_s2",),
    "core4_sectors": SECTOR_NAMES,
    "core5_HFsum": ("HFsum",),
    "core6_SC": ("SC",),
    "add7_FRCres": ("FRCres",),
    "add8_FRCsum": ("FRCsum",),
}
SIX = tuple(k for k in FAMILIES if k.startswith("core"))
SENSITIVITY = ("HFsum_r01", "SC_r01")
ALL_OUTPUTS = tuple(n for names in FAMILIES.values() for n in names) + SENSITIVITY


# --------------------------------------------------------------------------- #
# Input preparation
# --------------------------------------------------------------------------- #

def load_frame(path) -> np.ndarray:
    """Grayscale uint8 frame, decoded by the benchmark's own loader."""
    return upstream.load_fastgym().dataset.load_image(path)


def mmsim_input(img_u8: np.ndarray) -> np.ndarray:
    """Float32 image divided by its maximum, as in ``functions_mmsim.load_images``."""
    img = img_u8.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return img / img.max()


def mmiqa_rescale01_input(img_u8: np.ndarray) -> np.ndarray:
    """Float32 image min-max rescaled to [0, 1]: the 2024 MM-IQA script default (sensitivity only)."""
    img = img_u8.astype(np.float32)
    lo, hi = img.min(), img.max()
    with np.errstate(invalid="ignore", divide="ignore"):
        return (img - lo) / (hi - lo)


# --------------------------------------------------------------------------- #
# Upstream calls
# --------------------------------------------------------------------------- #

def fastgym_tenengrad(img_u8: np.ndarray) -> dict[str, float]:
    tables = upstream.load_fastgym().tables
    return {"tenengrad": float(tables.scalar_measures(img_u8)["tenengrad"])}


def _polar_config(total_only: bool):
    features = upstream.load_fastgym().features
    # Released controller configuration, with only ``total_only`` varied.
    return features.PolarConfig(total_only=total_only)


def fastgym_polar(img_u8: np.ndarray) -> dict[str, float]:
    """One upstream call returning steer_lmin_s2, the 12 sector-band magnitudes and polar_total."""
    features = upstream.load_fastgym().features
    cfg = _polar_config(total_only=False)
    vec = features.fft_polar_features(img_u8, polar=cfg)
    out = dict(zip(cfg.feature_names, (float(v) for v in vec)))
    wanted = ("steer_lmin_s2",) + SECTOR_NAMES + ("polar_total",)
    return {name: out[name] for name in wanted}


def fastgym_released_pair(img_u8: np.ndarray) -> dict[str, float]:
    """The two inputs of the released PPO controller, through its documented entry point."""
    features = upstream.load_fastgym().features
    vec = features.extract_observation(img_u8)  # DEFAULT_FEATURE_CONFIG
    return dict(zip(features.DEFAULT_FEATURE_CONFIG.active_feature_names, (float(v) for v in vec)))


def mmsim_hfsum(img01: np.ndarray) -> float:
    return float(upstream.load_mmsim().Image(img01).high_frequency_sum())


def mmsim_sc(img01: np.ndarray) -> float:
    return float(upstream.load_mmsim().Image(img01).structural_complexity())


FRC_NO_CUTOFF = 2.0  # value upstream returns for a 388-pixel frame when the curve never drops below 1/7


def mmsim_frc(img01: np.ndarray) -> tuple[float, float]:
    """FRC resolution and FRC sum from one upstream call.

    Upstream prints a console warning when the curve never reaches the 1/7
    threshold and then returns the smallest representable resolution. The print
    is silenced here; the value is passed through unchanged (see FRC_NO_CUTOFF).
    """
    with contextlib.redirect_stdout(io.StringIO()):
        res, total = upstream.load_mmsim().Image(img01).fourier_ring_correlation()
    return float(res), float(total)


# --------------------------------------------------------------------------- #
# Everything for one frame
# --------------------------------------------------------------------------- #

def _guard(fn, names: tuple[str, ...], errors: list[str]) -> dict[str, float]:
    """Run one upstream family; on an exception record it and return NaN for its outputs."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn()
    except Exception as exc:  # recorded, never hidden
        errors.append(f"{'/'.join(names)}: {type(exc).__name__}: {exc}")
        return {n: float("nan") for n in names}


def compute_all(img_u8: np.ndarray, sensitivity: bool = True) -> tuple[dict[str, float], list[str]]:
    """All named outputs for one grayscale uint8 frame, plus a list of upstream exceptions."""
    errors: list[str] = []
    out: dict[str, float] = {}
    out.update(_guard(lambda: fastgym_tenengrad(img_u8), ("tenengrad",), errors))
    out.update(_guard(lambda: fastgym_polar(img_u8),
                      ("steer_lmin_s2",) + SECTOR_NAMES + ("polar_total",), errors))
    f = mmsim_input(img_u8)
    out.update(_guard(lambda: {"HFsum": mmsim_hfsum(f)}, ("HFsum",), errors))
    out.update(_guard(lambda: {"SC": mmsim_sc(f)}, ("SC",), errors))
    out.update(_guard(lambda: dict(zip(("FRCres", "FRCsum"), mmsim_frc(f))), ("FRCres", "FRCsum"), errors))
    if sensitivity:
        r = mmiqa_rescale01_input(img_u8)
        out.update(_guard(lambda: {"HFsum_r01": mmsim_hfsum(r)}, ("HFsum_r01",), errors))
        out.update(_guard(lambda: {"SC_r01": mmsim_sc(r)}, ("SC_r01",), errors))
    return {name: out[name] for name in ALL_OUTPUTS if name in out}, errors
