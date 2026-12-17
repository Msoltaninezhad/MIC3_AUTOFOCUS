"""Vectorized X/Y verification for batched evaluation."""
import torch

from .catalog import XY_RESERVE


def history_obs(cur, previous, delta, q, hist, mean, scale, departures):
    stride = delta.sum(-1, keepdim=True)
    pair = (cur - previous) / stride.masked_fill(stride == 0, 1)
    diff = (cur.float() - previous.float()) / scale
    item = torch.cat([diff, delta / 2, torch.ones_like(delta[:, :1])], 1)
    hist = torch.cat([item[:, None], hist[:, :-1]], 1)
    obs = torch.cat([
        (cur.float() - mean) / scale, pair.float() / scale, delta / 2,
        q.flatten(1), hist.flatten(1), departures,
    ], 1)
    return hist, obs


class XY:
    """Track the two probes and optional return for X (phases 1–3) and Y (4–6)."""

    def __init__(self, n, dev):
        self.phase = torch.zeros(n, device=dev, dtype=torch.long)
        self.center = torch.zeros(n, device=dev, dtype=torch.float64)
        self.plus = self.center.clone()

    def choose(self, action, sharp, t, budget):
        # The batch planner numbers moves 0–11 and uses 12 for STOP.
        phase = self.phase
        start_x = (action == 12) & (phase == 0) & (t + 1 <= budget - XY_RESERVE)
        start_y = phase == 3
        act = action.clone()
        nxt = phase.clone()

        def set_move(mask, code, next_phase):
            nonlocal act, nxt
            act = torch.where(mask, code, act)
            nxt = torch.where(mask, next_phase, nxt)

        set_move(phase == 6, 12, 0)
        for axis, first in ((1, 1), (2, 4)):
            plus = phase == first
            minus = phase == first + 1
            self.plus = torch.where(plus, sharp, self.plus)
            set_move(plus, 4 * axis, first + 1)
            best = torch.stack([self.center, self.plus, sharp], 1).argmax(1)
            set_move(minus & (best == 0), 4 * axis + 2, first + 2)
            set_move(minus & (best == 1), 4 * axis + 3, first + 2)
            # If the negative probe won, the microscope is already at the best setting.
            if axis == 1:
                start_y = start_y | (minus & (best == 2))
            else:
                set_move(minus & (best == 2), 12, 0)

        self.center = torch.where(start_x | start_y, sharp, self.center)
        set_move(start_x, 6, 1)
        set_move(start_y, 10, 4)
        self.phase = nxt
        return act
