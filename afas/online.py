"""One image per call. Only the simulator can see the target and position."""
import json
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from sem_fastgym.features import extract_observation
from sem_fastgym.observation import ObservationBuilder
from .catalog import MANIFEST, MOVES, WEIGHTS, seeds, verify_file
from .miqa import Miqa
from .spectral import SpectralPolicy


class PPO:
    """Released plain47_64_64_32 ONNX actor with the authors' observation builder."""
    def __init__(self):
        for name in ("deploy_meta.json", "policy.onnx"):
            verify_file(WEIGHTS / name, MANIFEST["files"][name])
        meta = json.loads((WEIGHTS / "deploy_meta.json").read_text(encoding="utf-8"))
        if meta["stop_action"] != 0 or meta["feature_names"] != ["steer_lmin_s2", "polar_total"]:
            raise ValueError("Incompatible PPO metadata")
        self.builder = ObservationBuilder(meta)
        self.net = cv2.dnn.readNetFromONNX(str(WEIGHTS / "policy.onnx"))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def reset(self):
        self.builder.reset()

    def from_features(self, values, applied):
        obs = self.builder.build(values, step_delta=applied)
        self.net.setInput(obs.reshape(1, -1))
        code = int(self.net.forward()[0].argmax())
        return MOVES[code - 1] if code else None

    def decide(self, pixels, applied, step, budget):
        return self.from_features(extract_observation(pixels), applied)


def controller(model, seed=0, device="cpu"):
    """Build a frozen controller. Call reset before the first image of each episode."""
    if seed not in seeds(model):
        raise ValueError(f"No seed {seed} for {model}")
    if model == "M00":
        return PPO()
    if model == "M02-AO":
        return Miqa(seed)
    return SpectralPolicy(model == "Pred-XY", device)


def open_grid(path):
    grid = np.load(path, mmap_mode="r", allow_pickle=False)
    if grid.ndim == 3:
        n = round(len(grid) ** (1 / 3))
        grid = grid.reshape(n, n, n, 388, 388)
    if (grid.dtype != np.uint8 or grid.shape[0] not in (11, 13, 15)
            or grid.shape != (grid.shape[0],) * 3 + (388, 388)):
        raise ValueError(f"Expected a centered uint8 grid with a two-step margin, got {grid.shape}")
    return grid


@torch.inference_mode()
def episode(policy, grid, start, budget=15):
    """Count the initial acquisition, probes, returns and any attempted exit.

    Codes in the trace are STOP = 0, then moves 1..12 in MOVES order.
    Time the decoded image through the decision, including the first reset.
    """
    half = len(grid) // 2
    if len(start) != 3 or max(map(abs, start)) > min(5, half - 2):
        raise ValueError("Start must lie in the interior grid, excluding the two-step margin")
    if not 1 <= budget <= 50:
        raise ValueError("Image budget must be in [1, 50]")
    pos = np.asarray(start, dtype=int) + half
    trace, durations = [], []
    delta = (0, 0, 0)
    for step in range(1, budget + 1):
        frame = grid[tuple(pos)].copy()
        t0 = perf_counter_ns()
        if step == 1:
            policy.reset()
        delta = policy.decide(frame, delta, step, budget)
        code = 0 if delta is None else 1 + MOVES.index(delta)
        trace.append(code)
        durations.append(perf_counter_ns() - t0)
        if code == 0:
            outcome = "success" if (pos == half).all() else "wrong_stop"
            break
        if step == budget:
            outcome = "timeout"
            break
        pos += delta
        if (pos < 0).any() or (pos >= len(grid)).any():
            outcome = "left_area"
            step += 1
            break
    return dict(outcome=outcome, images=step, processed_frames=len(durations),
                actions=" ".join(map(str, trace)), ms=sum(durations) / 1e6,
                frame_ns=" ".join(map(str, durations)))
