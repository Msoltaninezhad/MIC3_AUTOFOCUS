# @author Mohammad Soltaninezhad
# @date 2026-12-17

"""μIQA-AFAS policies for image pairs, history and X/Y verification."""
from __future__ import annotations


import numpy as np
import torch
from torch import nn

from .catalog import MOVES, XY_RESERVE, arrays, restore
from .features import measure, transition


class TreeBank:
    """Evaluate numeric decision trees together, without loading Python objects.

    The direction model contains three 200-tree forests. Exported leaves point back to themselves.
    """
    def __init__(self, filename):
        self.data = arrays(filename)

    def leaves(self, x):
        a = self.data
        nodes = a["roots"]
        for _ in range(int(a["depth"])):
            go_left = x[a["cols"][nodes]] <= a["cuts"][nodes]
            nodes = np.where(go_left, a["left"][nodes], a["right"][nodes])
        return a["values"][nodes]

    def votes(self, pair):
        """For each axis return probabilities in negative, zero, positive order."""
        return self.leaves(pair).reshape(3, 200, 3).mean(1)


def history_network():
    """The two tanh hidden layers of the trained SEM-FASTGym imitation policy."""
    return nn.Sequential(nn.Linear(160, 256), nn.Tanh(), nn.Linear(256, 256),
                         nn.Tanh(), nn.Linear(256, 13))


def _verify_xy(initial):
    """Probe each stigmator at +1 and -1, then return to the best setting.

    Each yield requests exactly one acquired image. Starting at the candidate
    setting needs at most six further images across the two axes.
    """
    current = initial
    for axis in (1, 2):
        plus = yield MOVES[4 * axis + 2]
        minus = yield MOVES[4 * axis]
        best = int(np.argmax([current, plus, minus]))
        current = minus
        if best != 2:
            current = yield MOVES[4 * axis + 2 + best]


class Miqa:
    """History network with a budget-aware final X/Y search."""
    def __init__(self, seed):
        self.forest = TreeBank(f"forest_{seed}.npz")
        weights = arrays(f"history_{seed}.npz")
        self.mean = weights.pop("mean")
        self.scale = weights.pop("scale")
        self.net = history_network()
        restore(self.net, weights)

    def reset(self):
        self.prev = None
        self.probe = None
        self.relative = np.zeros(3, dtype=int)
        self.history = np.zeros((4, 24), dtype=np.float32)
        self.departures = {}

    def decide(self, pixels, applied, step, budget):
        cur = measure(pixels)
        if self.probe is not None:
            try:
                return self.probe.send(cur[0])
            except StopIteration:
                return None

        if step == 1:
            self.prev = cur
            return MOVES[2]  # A single positive Z probe provides the first pair.

        pair = transition(cur, self.prev, applied)
        votes = self.forest.votes(pair)
        used = self.departures.setdefault(tuple(self.relative), np.zeros(12, dtype=bool))
        used[MOVES.index(applied)] = True
        self.relative += applied
        seen = self.departures.get(tuple(self.relative), np.zeros(12, dtype=bool))
        change = cur.astype(np.float32) - self.prev.astype(np.float32)
        self.history[1:] = self.history[:-1].copy()
        self.history[0] = np.r_[change / self.scale, pair[40:] / 2, 1]
        self.prev = cur
        obs = np.r_[(pair[:20] - self.mean) / self.scale,
                    pair[20:40] / self.scale, pair[40:] / 2,
                    votes.ravel(), self.history.ravel(), seen].astype(np.float32)
        logits = self.net(torch.from_numpy(obs[None]))[0].numpy()
        selected = int(logits.argmax())
        if selected != 12:
            return MOVES[selected]
        if budget - step >= XY_RESERVE:
            self.probe = _verify_xy(cur[0])
            return next(self.probe)
        return None
