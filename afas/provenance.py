"""Bind derived feature tables and refits to their inputs and recipe."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def recipe(*names):
    return {name: digest(ROOT / name) for name in names}


def record(path, inputs):
    """Write the sidecar only after the data file is complete."""
    info = {"file": path.name, "sha256": digest(path), "inputs": inputs}
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(info, indent=2), encoding="utf-8")
    temporary.replace(path.with_suffix(".json"))


def check(path, inputs=None):
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        raise ValueError(f"{path.name}: missing provenance. Regenerate the data in a clean directory.")
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    if info["file"] != path.name or info["sha256"] != digest(path):
        raise ValueError(f"{path.name}: file identity or digest mismatch")
    if inputs is not None and inputs != info["inputs"]:
        raise ValueError(f"{path.name}: the source or generation recipe changed")
    return info["sha256"]
