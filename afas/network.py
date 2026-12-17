# @author Mohammad Soltaninezhad
# @date 2026-12-17

"""Causal FFT-Tuneformer, its training loss and the 12-action posterior planner.

The network predicts a location relative to the first image. No absolute
microscope origin or reference image enters its forward pass.
"""
import torch
from torch import nn
import torch.nn.functional as F

from .catalog import MOVES

R = 5
SIDE = 2 * R + 1
NCLS = SIDE ** 3
POS_MAX = 2 * R + 2
NBIN = 240
NFEAT = 3 * NBIN + 1
MOVES12 = torch.tensor(MOVES, dtype=torch.long)


def features(tok, floor):
    """(B, T, NBIN) log spectra and (B, T) log floors of a run -> (B, T, NFEAT) model inputs.

    Per frame: spectrum minus the first frame of the run, spectrum minus the previous
    frame, spectrum minus the frame's own noise floor, and the floor minus the first floor.
    """
    prev = torch.cat([tok[:, :1], tok[:, :-1]], 1)
    return torch.cat([(tok - tok[:, :1]) / 3.0, (tok - prev) / 3.0, (tok - floor[..., None]) / 3.0 - 1.0,
                      (floor - floor[:, :1])[..., None]], -1)


def features_last(tok, floor, t: int):
    """Inputs of frame ``t`` alone, (B, 1, NFEAT), equal to ``features(tok[:, :t + 1], floor[:, :t + 1])[:, -1:]``."""
    cols = [0, max(t - 1, 0), t]
    return features(tok[:, cols], floor[:, cols])[:, -1:]


class Block(nn.Module):
    """Pre-norm transformer block with causal self-attention and an optional key/value cache."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, cache=None, at: int = 0):
        """Full run (``cache=None``), or the single frame number ``at`` with keys and values of frames < at in ``cache``."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if cache is not None:            # fixed-size buffers, written in place: no memory growth over a run
            cache[0][:, :, at:at + 1], cache[1][:, :, at:at + 1] = k, v
            k, v = cache[0][:, :, :at + 1], cache[1][:, :, :at + 1]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None and t > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.n2(x))


class Tuneformer(nn.Module):
    def __init__(self, width: int = 192, layers: int = 4, heads: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NFEAT, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.pos = nn.ModuleList([nn.Embedding(2 * POS_MAX + 1, width) for _ in range(3)])
        self.move = nn.ModuleList([nn.Embedding(5, width) for _ in range(3)])     # last move per knob, -2..+2
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, NCLS)

    def embed(self, feat, rel, last):
        x = self.inp(feat)
        p = (rel + POS_MAX).clamp(0, 2 * POS_MAX)
        m = (rel - last).clamp(-2, 2) + 2
        for a in range(3):
            x = x + self.pos[a](p[..., a]) + self.move[a](m[..., a])
        return x

    def forward(self, feat, rel):
        """feat (B, T, NFEAT), rel (B, T, 3) integer positions relative to the start -> logits (B, T, NCLS).

        Attention is causal: the output at frame t uses frames 0..t only.
        """
        x = self.embed(feat, rel, torch.cat([rel[:, :1], rel[:, :-1]], 1))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def step(self, feat, rel, last, at: int, cache=None, length: int = 50):
        """Frame number ``at`` of a run: feat (B, 1, NFEAT), rel and the previous rel (B, 1, 3) -> logits (B, NCLS), cache.

        Gives the same output as frame ``at`` of ``forward`` on the whole run, at the cost of
        one frame. Pass ``cache=None`` at frame 0; the buffers are then made for ``length`` frames.
        """
        x = self.embed(feat, rel, last)
        if cache is None:
            b, _, d = x.shape
            heads = self.blocks[0].heads
            cache = [(x.new_zeros(b, heads, length, d // heads), x.new_zeros(b, heads, length, d // heads)) for _ in self.blocks]
        for block, c in zip(self.blocks, cache):
            x = block(x, c, at)
        return self.head(self.norm(x))[:, -1], cache


def target_class(start_logical):
    """Class of the target position relative to the start, which is minus the start offset."""
    t = -start_logical + R
    return (t[:, 0] * SIDE + t[:, 1]) * SIDE + t[:, 2]


def class_of(rel):
    """Class index of positions relative to the start, and whether they are representable."""
    inside = (rel.abs() <= R).all(-1)
    c = rel.clamp(-R, R) + R
    return (c[..., 0] * SIDE + c[..., 1]) * SIDE + c[..., 2], inside


def loss_fn(logits, truth, valid, aux: float = 1.0):
    """Cross-entropy of the joint target class at every valid frame, plus the mean per-knob cross-entropy.

    logits (B, T, NCLS), truth (B,), valid (B, T). The per-knob terms come from the same joint
    distribution (its three marginals), so they add no outputs; they give a learning signal
    while the exact joint position is still out of reach.
    """
    b, t, _ = logits.shape
    lp = logits.float().log_softmax(-1)
    tr = truth[:, None].expand(b, t)
    w = valid.float() / valid.sum().clamp(min=1)
    joint = -(lp.gather(2, tr[..., None])[..., 0] * w).sum()
    if not aux:
        return joint, joint
    q = lp.view(b, t, SIDE, SIDE, SIDE)
    parts = [(q.logsumexp((3, 4)), tr // (SIDE * SIDE)), (q.logsumexp((2, 4)), (tr // SIDE) % SIDE), (q.logsumexp((2, 3)), tr % SIDE)]
    knob = sum(-(m.gather(2, c[..., None])[..., 0] * w).sum() for m, c in parts) / 3
    return joint + aux * knob, joint


class Planner:
    """Chooses one of the 12 moves from a posterior over the target position.

    The score of a move is the expected number of moves still needed afterwards, with
    two-step moves allowed. A move is penalized when the posterior gives more than
    ``risk`` probability that it leaves the smallest possible open area (grid half-width 3
    plus the margin), which is the only area the controller can be sure of.
    """

    def __init__(self, device, margin: int = 2, risk: float = 0.02):
        self.device, self.risk = device, risk
        pos = torch.arange(-POS_MAX - 2, POS_MAX + 3, device=device)
        tgt = torch.arange(-R, R + 1, device=device)
        dist = (tgt[None, :] - pos[:, None]).abs()
        self.cost = torch.div(dist + 1, 2, rounding_mode="floor").float()      # (positions, SIDE)
        self.outside = (dist > 3 + margin).float()
        self.shift = POS_MAX + 2
        self.moves = MOVES12.to(device)
        self.axis = self.moves.abs().argmax(1)
        self.delta = self.moves.sum(1)

    def scores(self, prob, rel):
        q = prob.view(-1, 11, 11, 11)
        m = torch.stack([q.sum((2, 3)), q.sum((1, 3)), q.sum((1, 2))], 1)
        now = (m * self.cost[rel + self.shift]).sum(-1)
        base = now[:, 0] + now[:, 1] + now[:, 2]
        new = rel[:, self.axis] + self.delta + self.shift
        cost = (base[:, None] - now[:, self.axis]) + (m[:, self.axis]*self.cost[new]).sum(-1)
        return cost, (m[:, self.axis]*self.outside[new]).sum(-1)


    def choose(self, prob, rel):
        """Penalize likely exits and break ties with the frozen focus-first rule."""
        cost, risk = self.scores(prob, rel)
        cost = cost + 1e3 * (risk > self.risk)
        cost = cost + 1e-3 * (self.axis != 0).float()
        return cost.argmin(1)


class Fusion(Tuneformer):
    """Residual input branch shared by training and incremental inference.

    The contrastive projection head is used only while fitting the policy.
    """
    def __init__(self, mode: str):
        super().__init__(width=192, layers=4)
        self.mode = mode
        self.extra = {"fourier": 0, "votes": 9}[mode]
        if self.extra:
            self.branch = nn.Sequential(
                nn.Linear(9, 128, bias=False), nn.GELU(),
                nn.Dropout(.15), nn.Linear(128, 192, bias=False)
            )

    def embed(self, feat, rel, last):
        if feat.size(-1) != NFEAT + self.extra:
            raise ValueError(f"Unexpected feature width for {self.mode}")
        x = super().embed(feat[..., :NFEAT], rel, last)
        if self.extra:
            x = x + self.branch(feat[..., NFEAT:])
        return x
