"""Locate, verify and load the pinned upstream implementations.

No upstream source is copied into this repository. The two upstream checkouts
live outside it and are found through environment variables or the default
sibling paths. Every load is preceded by a SHA-256 check of the files we call,
so a changed upstream file stops the run instead of silently changing results.

Upstreams
---------
mmsim        Elena Corbetta, Multi-Marker Similarity (GPL-3.0)
             https://git.photonicdata.science/elena.corbetta/multi-marker-similarity
             revision dc2d52e12679e748ece5f12bf7372e0f7f783f4d
sem_fastgym  Zhang et al., SEM-FASTGym (MIT)
             https://github.com/zzy-kevin/SEM-FASTGym
             revision 95d5048c8623050ba747a8a16940952c23c87350 (recorded in the ZIP comment)
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKSPACE = REPO_ROOT.parent / "3.25"

ENV_MMSIM = "MIC3_MMSIM_DIR"
ENV_FASTGYM = "MIC3_FASTGYM_DIR"
ENV_DATA = "MIC3_DATA_DIR"

PINS: dict[str, dict] = {
    "mmsim": {
        "repository": "https://git.photonicdata.science/elena.corbetta/multi-marker-similarity",
        "revision": "dc2d52e12679e748ece5f12bf7372e0f7f783f4d",
        "license": "GPL-3.0",
        "sha256": {
            "image_metrics.py": "da91b372be8364eba9e62bcf623f0e14b0fbac920ae71b13b23c9eff08ef6f69",
            "image_class.py": "54f5e564e53817f8136fa3798a45b82c75cbe4d00f00247068993315d385797b",
            "functions_mmsim.py": "8b8a947dc6009757d2c0021fe32a6b91829d071319e86fa4b59218aa2329031a",
        },
    },
    "sem_fastgym": {
        "repository": "https://github.com/zzy-kevin/SEM-FASTGym",
        "revision": "95d5048c8623050ba747a8a16940952c23c87350",
        "license": "MIT",
        "sha256": {
            "sem_fastgym/features.py": "ce34cef57a6452e791f6fcd14cf42a793a6f24f8f8cee447d8dca34bbafca1a9",
            "sem_fastgym/dataset.py": "46b6b356580e5473bfe6aeb6f923176311e11e3eba272839302f1b946f0a473c",
            "baselines/tables.py": "dc9d470d06f480253dfc49d4add35e3e8870045d971c8635b8d7fcaf3dbc944e",
            "baselines/bench.py": "fc2ca99cc25114304b32017c9284c286083cd9fe4fe02c0dc99b47f1359627c9",
        },
    },
}


def mmsim_dir() -> Path:
    return Path(os.environ.get(ENV_MMSIM, _WORKSPACE / "multi-marker-similarity"))


def fastgym_dir() -> Path:
    return Path(os.environ.get(ENV_FASTGYM, _WORKSPACE / "SEM-FASTGym-main"))


def data_dir() -> Path:
    return Path(os.environ.get(ENV_DATA, fastgym_dir() / "data" / "sem_fastgym_v1"))


def folds_path() -> Path:
    return fastgym_dir() / "configs" / "folds_cv5.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(name: str) -> None:
    """Raise if any pinned upstream file is missing or differs from its recorded hash."""
    root = mmsim_dir() if name == "mmsim" else fastgym_dir()
    for rel, expected in PINS[name]["sha256"].items():
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"{name}: pinned file not found: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(
                f"{name}: {rel} does not match the pinned revision "
                f"{PINS[name]['revision'][:12]} (sha256 {actual[:12]} != {expected[:12]})"
            )


@dataclass(frozen=True)
class Mmsim:
    Image: type  # image_class.Image
    image_metrics: types.ModuleType
    functions_mmsim: types.ModuleType


@dataclass(frozen=True)
class FastGym:
    features: types.ModuleType  # sem_fastgym.features
    dataset: types.ModuleType  # sem_fastgym.dataset
    tables: types.ModuleType  # baselines.tables


_CACHE: dict[str, object] = {}


def load_mmsim() -> Mmsim:
    """Import Elena Corbetta's modules, unmodified, from the pinned checkout."""
    if "mmsim" not in _CACHE:
        verify("mmsim")
        root = str(mmsim_dir())
        if root not in sys.path:
            sys.path.insert(0, root)
        image_class = importlib.import_module("image_class")
        image_metrics = importlib.import_module("image_metrics")
        functions_mmsim = importlib.import_module("functions_mmsim")
        _CACHE["mmsim"] = Mmsim(image_class.Image, image_metrics, functions_mmsim)
    return _CACHE["mmsim"]  # type: ignore[return-value]


def load_fastgym() -> FastGym:
    """Import the SEM-FASTGym modules we call, unmodified, from the pinned source tree.

    ``sem_fastgym/__init__.py`` imports the Gymnasium environment, which is not a
    dependency of the three modules used here. To import those modules without
    installing Gymnasium, an empty namespace module named ``sem_fastgym`` is
    registered first, so Python resolves ``sem_fastgym.features`` and
    ``sem_fastgym.dataset`` from the upstream files without running ``__init__``.
    The upstream files themselves are executed as they are.
    """
    if "fastgym" not in _CACHE:
        verify("sem_fastgym")
        root = fastgym_dir()
        if "sem_fastgym" not in sys.modules:
            pkg = types.ModuleType("sem_fastgym")
            pkg.__path__ = [str(root / "sem_fastgym")]  # type: ignore[attr-defined]
            sys.modules["sem_fastgym"] = pkg
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        features = importlib.import_module("sem_fastgym.features")
        dataset = importlib.import_module("sem_fastgym.dataset")
        tables = importlib.import_module("baselines.tables")
        _CACHE["fastgym"] = FastGym(features, dataset, tables)
    return _CACHE["fastgym"]  # type: ignore[return-value]


def describe() -> str:
    lines = []
    for name, root in (("mmsim", mmsim_dir()), ("sem_fastgym", fastgym_dir())):
        pin = PINS[name]
        lines.append(f"{name}: {pin['repository']} @ {pin['revision']} ({pin['license']}) at {root}")
    lines.append(f"data: {data_dir()}")
    return "\n".join(lines)
