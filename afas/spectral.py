# @author Mohammad Soltaninezhad
# @date 2026-12-17

"""One-frame inference for the two FFT-Tuneformer controllers."""
from __future__ import annotations

import logging
from contextlib import nullcontext

import numpy as np
import torch

from .catalog import MOVES, XY_RESERVE, arrays, restore
from .features import Fourier, measure, transition
from .miqa import TreeBank, _verify_xy
from .network import Fusion, Planner, class_of, features_last

LOG = logging.getLogger(__name__)
THRESHOLD = 0.85


class SpectralPolicy:
    """Only the hybrid consumes forest predictions and verifies X/Y."""
    def __init__(self, hybrid, device):
        self.dev = torch.device(device)
        self.bf16 = self.dev.type == "cuda" and torch.cuda.is_bf16_supported()
        self.mode = "votes" if hybrid else "fourier"
        self.planner = Planner(self.dev)
        self.fft = Fourier(self.dev)
        weights = arrays("hybrid.npz" if hybrid else "fourier.npz")
        if hybrid:
            self.forest = TreeBank("forest_0.npz")
        self.net = Fusion(self.mode)
        restore(self.net, weights)
        self.net.to(self.dev)

    def reset(self):
        self.probe = self.prev = self.cache = None
        self.tokens = torch.zeros(1, 50, 240, device=self.dev)
        self.floor = torch.zeros(1, 50, device=self.dev)
        self.rel = torch.zeros(1, 50, 3, device=self.dev, dtype=torch.long)

    def _auxiliary(self, pixels, applied, t):
        cur = measure(pixels)
        if t == 0:
            # A centered uniform vote is neutral until a pair exists.
            extra = torch.zeros(1, 1, 9, device=self.dev)
        else:
            q = self.forest.votes(transition(cur, self.prev, applied))
            extra = torch.as_tensor(q, dtype=torch.float32, device=self.dev).view(1, 1, 9)
            extra = (extra - 1 / 3) * 3
        self.prev = cur
        return extra

    def decide(self, pixels, applied, step, budget):
        if self.probe is not None:
            try:
                return self.probe.send(measure(pixels)[0])
            except StopIteration:
                return None
        t = step - 1
        prev = max(t - 1, 0)
        if t:
            self.rel[:, t] = self.rel[:, prev] + torch.as_tensor(applied, device=self.dev)
        raw = self.fft(pixels[None])
        spec, floor = raw[:, :240], raw[:, 240:]
        self.floor[:, t] = floor[:, 0]
        spec = floor + torch.log1p(torch.relu(torch.exp(spec - floor) - 1))
        self.tokens[:, t] = spec
        x = features_last(self.tokens, self.floor, t)
        if self.mode != "fourier":
            x = torch.cat([x, self._auxiliary(pixels, applied, t)], dim=-1)
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext()
        with ctx:
            logits, self.cache = self.net.step(x, self.rel[:, t:t+1],
                                               self.rel[:, prev:prev+1], t, self.cache)
        prob = logits.float().softmax(-1)
        index, inside = class_of(self.rel[:, t])
        here = prob.gather(1, index[:, None])[:, 0]
        stop = inside & (here >= THRESHOLD)
        action = self.planner.choose(prob, self.rel[:, t])
        if LOG.isEnabledFor(logging.DEBUG):
            LOG.debug("Image %d, posterior at current position %.6f", step, here.item())
        code = torch.where(stop, -1, action).item()
        if code == -1 and self.mode == "votes" and budget - step >= XY_RESERVE:
            self.probe = _verify_xy(self.prev[0])
            return next(self.probe)
        return None if code == -1 else MOVES[code]
