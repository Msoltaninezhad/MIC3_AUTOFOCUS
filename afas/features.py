# @author Mohammad Soltaninezhad
# @date 2026-12-17

"""Calibrated single-frame measurements and FFT-Tuneformer spectral tokens."""
import numpy as np
import torch

from sem_fastgym.features import PolarConfig, fft_polar_features

_CONFIG = PolarConfig(total_only=False)


def measure(image: np.ndarray) -> np.ndarray:
    """Return 20 logged features in the exact forest training order.

    SEM-FASTGym returns the total last. The forest expects it second.
    The final six contrasts compare perpendicular sectors, band by band.
    """
    raw = fft_polar_features(image, polar=_CONFIG)
    if raw.shape != (14,) or not np.isfinite(raw).all() or (raw <= 0).any():
        raise ValueError("No usable directional texture. Check exposure and specimen contrast.")
    logs = np.log(np.r_[raw[0], raw[-1], raw[1:-1]])
    sectors = logs[2:].reshape(4, 3)
    return np.r_[logs, (sectors[:2] - sectors[2:]).T.ravel()]


def transition(current, previous, move):
    """Signed change per step preserves the distinction between opposite moves."""
    return np.r_[current, (current - previous) / sum(move), move].astype(np.float32)


R_EDGES = (6, 9, 12, 16, 20, 25, 31, 38, 47, 58, 71, 87, 106, 129, 157, 194)
N_R = len(R_EDGES) - 1
N_T = 16
FLOOR_FREQ = 0.4  # cycles per pixel; the upstream beam fit uses the same cut for its noise start value

_LABELS: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _labels(shape: tuple[int, int]):
    cached = _LABELS.get(shape)
    if cached is None:
        h, w = shape
        fx = np.fft.rfftfreq(w)[None, :] * w
        fy = np.fft.fftfreq(h)[:, None] * h
        fx, fy = np.broadcast_arrays(fx, fy)
        r = np.hypot(fx, fy)
        theta = np.mod(np.arctan2(fy, fx), np.pi)
        width = np.pi / N_T
        a = np.floor((theta + width / 2) / width).astype(np.int64) % N_T
        rb = np.searchsorted(np.asarray(R_EDGES, float), r, side="right") - 1
        # The fx == 0 column holds each frequency twice (conjugate pair); keep one copy.
        valid = (r >= R_EDGES[0]) & (r < R_EDGES[-1]) & ~((fx == 0) & (fy < 0))
        label = np.where(valid, rb * N_T + a, -1).ravel()
        keep = label >= 0
        counts = np.bincount(label[keep], minlength=N_R * N_T).astype(np.float64)
        if (counts == 0).any():
            raise ValueError("empty polar bin; change R_EDGES or N_T")
        floor_mask = (np.hypot(fx / w, fy / h) > FLOOR_FREQ).ravel()
        cached = (label, counts, floor_mask)
        _LABELS[shape] = cached
    return cached


class Fourier:
    """Periodic boundary correction, 240 log-power bins and a high-frequency floor.

    Use float64 during the FFT to match the saved training features, then
    convert the tokens to float32 before model evaluation.
    """
    def __init__(self, dev):
        labels, counts, floor = _labels((388, 388))
        self.ix = torch.tensor(np.flatnonzero(labels >= 0), device=dev, dtype=torch.long)
        self.bin = torch.tensor(labels[labels >= 0], device=dev)
        self.floor = torch.tensor(np.flatnonzero(floor), device=dev, dtype=torch.long)
        self.counts = torch.tensor(counts, device=dev)
        v = 2 * torch.cos(torch.arange(388, device=dev, dtype=torch.double) * (2*np.pi/388))
        self.denom = v[:, None] + v[None, :195] - 4
        self.denom[0, 0] = 1

    def __call__(self, frames):
        u = torch.as_tensor(frames, device=self.denom.device, dtype=torch.double)
        v = torch.zeros_like(u)
        v[:, 0] = u[:, -1]-u[:, 0]
        v[:, -1] = -v[:, 0]
        v[:, :, 0] += u[:, :, -1]-u[:, :, 0]
        v[:, :, -1] += u[:, :, 0]-u[:, :, -1]
        sm = torch.fft.rfft2(v) / self.denom
        sm[:, 0, 0] = 0
        power = (torch.fft.rfft2(u)-sm).abs().square().flatten(1)
        sums = power.new_zeros((len(u), 240))
        sums.scatter_add_(1, self.bin.expand(len(u), -1), power.index_select(1, self.ix))
        token = (sums/self.counts).clamp_min(1e-12).log()
        floor = torch.quantile(power.index_select(1, self.floor), .5, dim=1)
        return torch.cat([token, (floor[:, None]/np.log(2)).clamp_min(1e-12).log()], 1).float()


def bin_centres() -> tuple[np.ndarray, np.ndarray]:
    """Geometric-mean radius of each radial bin (cycles per pixel, for 388 px) and bin angles."""
    e = np.asarray(R_EDGES, float)
    return np.sqrt(e[:-1] * e[1:]) / 388.0, np.arange(N_T) * np.pi / N_T
