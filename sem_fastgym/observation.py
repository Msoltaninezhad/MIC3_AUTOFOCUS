"""Observation builder extracted from SEM-FASTGym scripts/afas_rl_v2.py (MIT)."""
import numpy as np

class ObservationBuilder:
    """Stateful builder mirroring ``PlainTrajectoryWrapper`` (47-D for plain47)."""

    _DIRS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    _AXIS_IDX = {"Z": 0, "X": 1, "Y": 2}

    def __init__(self, meta: dict):
        layout = meta.get("observation_layout") or {}
        plain_history = int(layout.get("plain_history", 0))
        if plain_history <= 0:
            raise ValueError("afas_rl_v2 requires a plain-trajectory bundle (plain_history > 0)")
        raw_n = int(meta["n_features"])
        channels_cfg = layout.get("plain_channels")
        self._channels = (
            np.arange(raw_n, dtype=int)
            if channels_cfg is None
            else np.asarray(channels_cfg, dtype=int).reshape(-1)
        )
        self._n = int(self._channels.size)
        mean = np.asarray(meta["normalizer"]["mean"], dtype=np.float64).reshape(-1)
        std = (
            np.asarray(meta["normalizer"]["std"], dtype=np.float64).reshape(-1)
            + float(meta["normalizer"]["eps"])
        )
        if mean.shape != (raw_n,) or std.shape != (raw_n,) or not (std > 0).all():
            raise ValueError(f"normalizer mean/std must have {raw_n} entries with std > 0")
        self._mean = mean[self._channels]
        self._std = std[self._channels]

        self._L = 0 if layout.get("plain_no_history", False) else plain_history
        self._relative = bool(layout.get("plain_relative", True))
        self._trend = bool(layout.get("plain_trend", False))
        self._ratio = bool(layout.get("plain_ratio", True))
        self._filled = not bool(layout.get("plain_no_filled", True))
        self._neighbours = not bool(layout.get("plain_no_neighbours", False))
        self._current = not bool(layout.get("plain_no_current", False))
        self._zscore = not bool(layout.get("plain_no_zscore", False))
        self.stop_action = int(meta["stop_action"])
        self.moves = {int(k): (v[0], int(v[1])) for k, v in meta["moves"].items()}

        self._z = self._n if self._current else 0
        self._cur_width = self._z + self._n * (3 if self._trend else 1 if self._ratio else 0)
        self._nb_width = len(self._DIRS) * (1 + self._n) if self._neighbours else 0
        self._flag = 1 if self._filled else 0
        self._slot = self._flag + self._n + 3
        self.dim = self._cur_width + self._nb_width + self._L * self._slot
        if self.dim != int(meta["observation_dim"]):
            raise ValueError(
                f"computed observation_dim {self.dim} != bundle metadata {meta['observation_dim']}"
            )
        self.reset()

    def reset(self) -> None:
        self._u = (0, 0, 0)
        self._best = None
        self._seen: dict[tuple[int, int, int], np.ndarray] = {}
        self._past: list[tuple[tuple[int, int, int], np.ndarray]] = []

    def _shown(self, log_f: np.ndarray, log_f_now: np.ndarray) -> np.ndarray:
        if self._relative:
            return log_f - log_f_now
        return (log_f - self._mean) / self._std if self._zscore else log_f

    def build(self, features, last_action=None, step_delta=None) -> np.ndarray:
        if step_delta is not None:
            self._u = (
                self._u[0] + int(step_delta[0]),
                self._u[1] + int(step_delta[1]),
                self._u[2] + int(step_delta[2]),
            )
        elif last_action is not None and int(last_action) != self.stop_action:
            axis, change = self.moves[int(last_action)]
            k = self._AXIS_IDX[axis]
            self._u = tuple(c + change if i == k else c for i, c in enumerate(self._u))

        raw = np.asarray(features, dtype=np.float64).reshape(-1)
        if not (np.isfinite(raw).all() and (raw > 0.0).all()):
            raise RuntimeError(
                f"non-positive or non-finite sharpness features {raw.tolist()} (blank ROI?)"
            )
        log_f = np.log(raw)[self._channels]
        u, n = self._u, self._n
        out = np.zeros(self.dim, dtype=np.float32)
        if self._z:
            out[:n] = (log_f - self._mean) / self._std if self._zscore else log_f
        if (self._trend or self._ratio) and self._past:
            out[self._z:self._z + n] = log_f - self._past[0][1]
        if self._trend and self._past:
            out[2 * n:3 * n] = np.sign(log_f - self._past[-1][1])
            out[3 * n:4 * n] = np.sign(log_f - self._best)
        self._best = log_f if self._best is None else np.maximum(self._best, log_f)
        if self._neighbours:
            for k, d in enumerate(self._DIRS):
                nb = self._seen.get((u[0] + d[0], u[1] + d[1], u[2] + d[2]))
                if nb is not None:
                    off = self._cur_width + k * (1 + n)
                    out[off] = 1.0
                    out[off + 1:off + 1 + n] = self._shown(nb, log_f)
        base = self._cur_width + self._nb_width
        recent = self._past[-self._L:] if self._L else []
        for i, (spot, values) in enumerate(reversed(recent)):
            off = base + i * self._slot
            if self._filled:
                out[off] = 1.0
            off += self._flag
            out[off:off + n] = self._shown(values, log_f)
            out[off + n:off + n + 3] = [p - q for p, q in zip(spot, u)]
        self._seen[u] = log_f
        self._past.append((u, log_f))
        return out
