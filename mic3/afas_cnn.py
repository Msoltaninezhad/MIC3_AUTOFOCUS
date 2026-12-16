"""Project-specific full-frame AFAS estimator. Axis order is always (Z, X, Y)."""

from functools import lru_cache
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from mic3 import data, metrics


POLAR = ("steer_lmin_s2", "polar_total", *metrics.SECTOR_NAMES)
AXES = data.LABELS
PROTOCOLS = ("focus-pair", "focus-triplet", "action-pair")


def frame_manifest(volumes, table):
    """Cross-check cached upstream measurements against the released label files."""
    keys = ["volume", "filename", *AXES]
    measured = pd.read_csv(table, usecols=keys + list(POLAR))
    records = [row for volume in volumes for row in data.read_labels(volume)]
    labels = pd.DataFrame(records, columns=keys)
    if set(labels.volume) != set(volumes) or labels.duplicated(["volume", *AXES]).any():
        raise ValueError("Missing volume or duplicate lattice point in image labels")
    frames = labels.merge(measured, on=keys, how="left", validate="one_to_one")
    if not np.isfinite(frames[list(POLAR)].to_numpy()).all():
        raise ValueError("Missing or nonfinite upstream Fourier values for a labeled frame")
    return frames


@lru_cache(maxsize=int(os.environ.get("MIC3_FRAME_CACHE_SIZE", "256")))
def read_pixels(path):
    image = metrics.load_frame(path)
    if image.shape != (388, 388) or image.dtype != np.uint8:
        raise ValueError(f"Expected a full 388 x 388 uint8 SEM frame at {path}")
    return torch.from_numpy(image).unsqueeze(0)


class Observations(Dataset):
    """Each label describes the centre. Input displacements are relative to it.

    Focus protocols use exactly the same examples and require both flanks to
    exist. A pair receives just the chosen flank. Neither sees a true coordinate.
    Action pairs support single-axis displacements of ±1 and ±2, including X/Y.
    """

    def __init__(self, frames, protocol):
        if protocol not in PROTOCOLS:
            raise ValueError(f"Unknown observation protocol {protocol}")
        self.frames = frames.reset_index(drop=True)
        self.paths = [data.frame_path(r.volume, r.filename) for r in self.frames.itertuples()]
        self.polar = torch.tensor(self.frames[list(POLAR)].to_numpy(), dtype=torch.float32)
        positions = self.frames[list(AXES)].to_numpy(dtype=np.int64)
        self.corrections = torch.from_numpy(-positions)
        lookup = {(v, *p): i for i, (v, p) in enumerate(zip(self.frames.volume, positions))}
        axes = range(3) if protocol == "action-pair" else (0,)
        steps = (-2, -1, 1, 2) if protocol == "action-pair" else (-1, 1)
        observations = []
        moves = []
        for i, (v, p) in enumerate(zip(self.frames.volume, positions)):
            for axis in axes:
                for step in steps:
                    d = np.zeros(3, dtype=np.int64)
                    d[axis] = step
                    flank = lookup.get((v, *(p + d)))
                    if flank is None:
                        continue
                    if protocol != "action-pair":
                        opposite = lookup.get((v, *(p - d)))
                        if opposite is None:
                            continue
                    if protocol == "focus-triplet":
                        observations.append((i, flank, opposite))
                        moves.append((d, -d))
                    else:
                        observations.append((i, flank))
                        moves.append((d,))
        if not observations:
            raise ValueError("No compatible observations")
        self.indices = torch.tensor(observations)
        self.moves = torch.from_numpy(np.asarray(moves, dtype=np.float32))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        ids = self.indices[i]
        images = torch.stack([read_pixels(self.paths[j]) for j in ids.tolist()])
        return images, self.polar[ids], self.moves[i], self.corrections[ids[0]]


class AFASNet(nn.Module):
    """One encoder shared by all full frames. Separate offset and exact-STOP heads."""

    def __init__(self, radius, polar_mean, polar_scale):
        super().__init__()
        self.radius = radius
        self.register_buffer("polar_mean", torch.as_tensor(polar_mean, dtype=torch.float32))
        self.register_buffer("polar_scale", torch.as_tensor(polar_scale, dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        width = 64 + len(POLAR)
        self.compare = nn.Sequential(nn.Linear(width + 3, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(width + 96, 96), nn.SiLU())
        self.offset = nn.Linear(96, 3 * (2 * radius + 1))
        self.stop = nn.Linear(96, 1)

    def forward(self, images, polar, relative_moves):
        batch, views = images.shape[:2]
        pixels = images.flatten(0, 1).float() / 255.0
        encoded = self.encoder(pixels).reshape(batch, views, -1)
        return self.from_embeddings(encoded, polar, relative_moves)

    def from_embeddings(self, encoded, polar, relative_moves):
        """Score acquired views after encoding. Embeddings may be cached for a frozen model."""
        features = (polar.clamp_min(1e-30).log() - self.polar_mean) / self.polar_scale
        descriptors = torch.cat((encoded, features), dim=-1)
        centre = descriptors[:, 0]
        changes = descriptors[:, 1:] - centre[:, None]
        evidence = self.compare(torch.cat((changes, relative_moves), dim=-1)).mean(dim=1)
        h = self.head(torch.cat((centre, evidence), dim=-1))
        return self.offset(h).reshape(h.shape[0], 3, -1), self.stop(h).squeeze(1)
