"""On-device simulation for learning and replay. Only the simulator indexes absolute positions."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from . import features as spectra
from . import network as rf
from . import provenance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = [f"vol_{i:02}" for i in range(1, 41)]
EXTRA = [f"aug_{i:02}" for i in range(1, 41)]
DEV = [f"dev_{i:02}" for i in range(1, 11)]
TEST = [f"ext_{i:02}" for i in range(1, 41)]
TIES = ("random", "stig_first", "focus_first")


def device():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA device with BF16 support")
    torch.set_num_threads(2)
    return torch.device("cuda")


@dataclass
class Cache:
    vols: list[str]
    half: np.ndarray    # (V, 3) half-width of the recorded grid
    open: np.ndarray    # (V, 3) half-width of the open area = half + margin
    base: np.ndarray    # (V,) first flat index of each region
    tok: np.ndarray     # (N, N_R, N_T) float32
    floor: np.ndarray   # (N,) float32
    real: np.ndarray    # (N,) bool
    margin: int

    def index(self, v, off):
        """Flat frame index for region index ``v`` and offsets ``off`` (..., 3). Arrays broadcast."""
        off = np.asarray(off)
        o, s = self.open[v], 2 * self.open[v] + 1
        return self.base[v] + ((off[..., 0] + o[..., 0]) * s[..., 1] + (off[..., 1] + o[..., 1])) * s[..., 2] \
            + (off[..., 2] + o[..., 2])

    def starts(self):
        """Every recorded setting of every region: (region index, offset) arrays."""
        vs, offs = [], []
        for v, h in enumerate(self.half):
            g = np.stack(np.meshgrid(*(np.arange(-x, x + 1) for x in h), indexing="ij"), -1).reshape(-1, 3)
            vs.append(np.full(len(g), v)); offs.append(g)
        return np.concatenate(vs), np.concatenate(offs)

def aug_permutations() -> torch.Tensor:
    """(32, NBIN) gather indices: 16 rotations of the angular axis, each with and without a mirror."""
    out = []
    a = np.arange(spectra.N_T)
    for mirror in (0, 1):
        for k in range(spectra.N_T):
            src = (a - k) % spectra.N_T
            if mirror:
                src = (-src) % spectra.N_T
            out.append((np.arange(spectra.N_R)[:, None] * spectra.N_T + src[None, :]).ravel())
    return torch.tensor(np.array(out), dtype=torch.long)


@dataclass
class World:
    """What the runs of one batch are made of. Only ``observe`` reads it; the model never does."""
    region: torch.Tensor                 # (n,) region index
    start: torch.Tensor                  # (n, 3) logical start offset from the target
    sign: torch.Tensor                   # (n, 3) knob sign relabelling
    swap: torch.Tensor                   # (n,) X and Y knobs exchanged
    aug: torch.Tensor                    # (n,) spectrum permutation
    lim: torch.Tensor                    # (n, 3) half-width of the open area, logical knob order
    randomised: bool = False             # randomised observation model (training jitter or a fixed noise floor)
    tex: torch.Tensor | None = None      # (n, NBIN) log gain of the specimen spectrum
    noise: torch.Tensor | None = None    # (n,) standard deviation of per-bin noise on the log spectrum


class Data:
    """Frame cache on the device, with lookup from logical knob coordinates to frames."""

    def __init__(self, cache: Cache, device):
        self.device = device
        self.vols = cache.vols
        self.tok = torch.tensor(cache.tok.reshape(len(cache.tok), -1), device=device)
        self.floor = torch.tensor(cache.floor, device=device)
        self.real = torch.tensor(cache.real, device=device)
        self.half = torch.tensor(cache.half, device=device)
        self.open = torch.tensor(cache.open, device=device)
        self.base = torch.tensor(cache.base, device=device)
        self.perm = aug_permutations().to(device)
        vs, offs = cache.starts()
        self.start_region = torch.tensor(vs, device=device)
        self.start_offset = torch.tensor(offs, device=device)
        # Sampling weights that give every region the same total weight.
        counts = torch.bincount(self.start_region).float()
        self.start_weight = 1.0 / counts[self.start_region]
        radius, angle = spectra.bin_centres()
        u = np.log(radius)
        u = 2 * (u - u.min()) / (u.max() - u.min()) - 1
        u, th = np.repeat(u, spectra.N_T), np.tile(angle, spectra.N_R)
        # Smooth shapes for the random change of the specimen spectrum: level, slope, curvature, two oriented terms.
        self.tex_basis = torch.tensor(np.stack([np.ones_like(u), u, u * u - 1 / 3, np.cos(2 * th) * (1 + u) / 2,
                                                np.sin(2 * th) * (1 + u) / 2]), dtype=torch.float32, device=device)
        self.tex_scale = torch.tensor([0.7, 1.0, 0.5, 0.25, 0.25], device=device)

    def frame(self, region, logical, sign, swap):
        """Flat frame index of logical offsets (B, 3) under a per-run knob relabelling."""
        z = logical[:, 0] * sign[:, 0]
        lx, ly = logical[:, 1] * sign[:, 1], logical[:, 2] * sign[:, 2]
        x = torch.where(swap, ly, lx)
        y = torch.where(swap, lx, ly)
        o = self.open[region]
        s = 2 * o + 1
        return self.base[region] + ((z + o[:, 0]) * s[:, 1] + (x + o[:, 1])) * s[:, 2] + (y + o[:, 2])

    def to_logical(self, physical, sign, swap):
        lx = torch.where(swap, physical[:, 2], physical[:, 1]) * sign[:, 1]
        ly = torch.where(swap, physical[:, 1], physical[:, 2]) * sign[:, 2]
        return torch.stack([physical[:, 0] * sign[:, 0], lx, ly], 1)

    def observe(self, world: World, pos, generator=None):
        """Binned log spectrum (n, NBIN), log noise floor (n,) and cache index (n,) at logical positions ``pos``."""
        idx = self.frame(world.region, pos, world.sign, world.swap)
        tok = torch.gather(self.tok[idx], 1, self.perm[world.aug])
        floor = self.floor[idx]
        if not world.randomised:
            return tok, floor, idx
        excess = torch.relu(torch.exp(tok - floor[:, None]) - 1)         # power over the floor, in units of the floor
        if world.tex is not None:
            excess = excess * torch.exp(world.tex)
        tok = floor[:, None] + torch.log1p(excess)
        if world.noise is not None:
            tok = tok + world.noise[:, None] * torch.randn(tok.shape, device=self.device, generator=generator)
        return tok, floor, idx


def sample_world(data: Data, n: int, generator, augment: float, texture: float = 0.0) -> World:
    """Random starts (equal weight per region) with a random knob relabelling and spectrum permutation.

    With ``texture`` > 0 every run also gets a random smooth change of the specimen spectrum
    (amplitude scaled by ``texture``) and a noise level.
    """
    dev = data.device

    def uni(*shape):
        return torch.rand(*shape, device=dev, generator=generator)

    pick = torch.multinomial(data.start_weight, n, replacement=True, generator=generator)
    region, physical = data.start_region[pick], data.start_offset[pick]
    on = uni(n) < augment
    sign = torch.where(on[:, None], torch.randint(0, 2, (n, 3), device=dev, generator=generator) * 2 - 1, 1)
    swap = on & (uni(n) < 0.5)
    aug = torch.where(on, torch.randint(0, len(data.perm), (n,), device=dev, generator=generator), 0)
    start = data.to_logical(physical, sign, swap)
    lim = data.to_logical(data.open[region], torch.ones_like(sign), swap)
    world = World(region, start, sign, swap, aug, lim)
    if texture <= 0:
        return world
    world.randomised = True
    if texture > 0:
        world.tex = texture * (torch.randn(n, 5, device=dev, generator=generator) * data.tex_scale) @ data.tex_basis
    # Consume the two original random draws so batches match the saved recipe.
    uni(n)
    uni(n)
    world.noise = 0.03 * uni(n)
    return world


def score(p_here, at_target, exit_image, tau: float, budgets=(10, 15)):
    """Outcome and image count of every start for one stop threshold and each budget.

    The controller stops at the first frame whose target probability reaches ``tau``,
    including the last frame of the budget. An exit counts when its image fits the budget
    and no stop came first.
    """
    n, steps = p_here.shape
    frames = torch.arange(1, steps + 1, device=p_here.device)[None, :]
    stop_at = torch.where(p_here >= tau, frames, steps + 1).min(1).values
    visit = torch.where(at_target, frames, steps + 1).min(1).values
    ok = at_target.gather(1, (stop_at - 1).clamp(max=steps - 1)[:, None])[:, 0]
    out = {}
    for b in budgets:
        stopped = stop_at <= b
        left = ~stopped & (exit_image > 0) & (exit_image <= b)
        left = left | (stopped & (exit_image > 0) & (exit_image <= stop_at))
        stopped = stopped & ~left
        code = torch.where(stopped & ok, 0, torch.where(stopped, 1, torch.where(left, 3, 2)))
        images = torch.where(stopped, stop_at, torch.where(left, exit_image, b))
        first = torch.where(visit <= images, visit, 0)
        out[b] = (code.cpu().numpy(), images.cpu().numpy(), first.cpu().numpy())
    return out

class TrainingPlanner(rf.Planner):
    def choose(self, prob, rel, tie="random", eps=None, generator=None):
        """Index of the chosen move. ``tie`` is a rule name or a (B,) tensor of indices into ``TIES``."""
        cost, risk = self.scores(prob, rel)
        cost = cost + 1e3 * (risk > self.risk)
        if isinstance(tie, str):
            tie = torch.full((len(prob),), TIES.index(tie), device=self.device)
        bias = torch.stack([torch.rand(cost.shape, device=self.device, generator=generator),
                            (self.axis == 0).float().expand_as(cost),      # stig_first: correct X and Y first, focus last
                            (self.axis != 0).float().expand_as(cost)])     # focus_first
        cost = cost + 1e-3 * bias[tie, torch.arange(len(prob), device=self.device)]
        move = cost.argmin(1)
        if eps is not None:
            rand = torch.randint(0, 12, move.shape, device=self.device, generator=generator)
            move = torch.where(torch.rand(move.shape, device=self.device, generator=generator) < eps, rand, move)
        return move



def dataset(vols, dev, hybrid=False, features=DATA / "features", training=False):
    """Grid order and valid starts are fixed by the data, with two margin steps."""
    if training and (set(vols) & set(TEST) or vols not in (TRAIN + EXTRA, DEV)):
        raise ValueError("Unexpected training or development set")
    if set(vols) & set(TEST) and not set(vols) <= set(TEST):
        raise ValueError("Never mix external and training data")
    tokens, floors, raw, halves, bases, masks = [], [], [], [], [], []
    total = 0
    for v in vols:
        source = features / (v + ".npz")
        if training or source.with_suffix(".json").exists():
            provenance.check(source)
        with np.load(source, allow_pickle=False) as z:
            tok, f, x = z["tok"], z["floor"], z["raw"]
        h = round(len(tok) ** (1 / 3)) // 2 - 2
        if h not in (3, 4, 5) or (v not in TRAIN and h != 4) or (2*h+5)**3 != len(tok):
            raise ValueError(f"Incorrect grid size for {v}")
        if x.shape != (len(tok), 20) or tok.shape != (len(tok), 15, 16) or f.shape != (len(tok),):
            raise ValueError(f"Incorrect feature shape for {v}")
        if not all(np.isfinite(a).all() for a in (tok, f, x)):
            raise ValueError(f"Nonfinite input for {v}")
        bases.append(total)
        total += len(tok)
        tokens.append(tok)
        floors.append(f)
        raw.append(x)
        halves.append([h] * 3)
        masks.append((np.abs(np.indices((2*h+5,)*3) - h-2).max(0) <= h).ravel())
    h = np.array(halves)
    cache = Cache(vols, h, h + 2, np.array(bases), np.concatenate(tokens),
                  np.concatenate(floors), np.concatenate(masks), 2)
    data = Data(cache, dev)
    data.raw = torch.as_tensor(np.concatenate(raw), device=dev)
    data.hybrid = hybrid
    if hybrid and training:
        predictions = []
        for v in vols:
            path = features.parent / "oof" / (v + ".npy")
            provenance.check(path, {"features": provenance.digest(features / (v + ".npz")),
                                    "recipe": provenance.recipe("configs/folds_cv5.json", "training/forests.py",
                                                                "configs/training_pairs.json")})
            predictions.append(np.load(path, allow_pickle=False))
        pred = np.concatenate(predictions)
        if pred.shape != (total, 12, 3, 3):
            raise ValueError("Invalid out-of-fold predictions")
        data.vote = torch.tensor(pred, device=dev)
    return data
