# @author Mohammad Soltaninezhad
# @date 2026-12-17

"""Branch names and verified numeric checkpoint loading."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

WEIGHTS = Path(os.environ.get("AFAS_CHECKPOINTS", Path(__file__).resolve().parents[1] / "checkpoints"))
MANIFEST = json.loads((WEIGHTS / "manifest.json").read_text(encoding="utf-8"))
MODELS = {
    "M00": "Authors’ PPO",
    "M02-AO": "μIQA-AFAS",
    "RFm-F+C": "FFT-Tuneformer — Contrastive Fourier",
    "Pred-XY": "FFT-Tuneformer — μIQA-AFAS",
}
XY_RESERVE = 6  # Two probes and a possible return on each stigmator.

# The public move convention is (focus, stigmator X, stigmator Y).
MOVES = tuple(tuple(d if i == axis else 0 for i in range(3))
              for axis in range(3) for d in (-2, -1, 1, 2))


def seeds(model: str) -> tuple[int, ...]:
    """List the all-40 checkpoints available for a particular model."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(MODELS)}")
    return (0, 1, 2) if model == "M02-AO" else (0,)


def verify_file(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Restore the original file.")


def arrays(name: str) -> dict[str, np.ndarray]:
    """Reject changed archives and never unpickle objects in the distribution."""
    verify_file(WEIGHTS / name, MANIFEST["files"][name])
    with np.load(WEIGHTS / name, allow_pickle=False) as archive:
        return dict(archive)


def restore(module: torch.nn.Module, values: dict[str, np.ndarray]) -> None:
    """Check all tensor keys and shapes before inference."""
    module.load_state_dict({k: torch.from_numpy(v) for k, v in values.items()}, strict=True)
    module.eval().requires_grad_(False)
