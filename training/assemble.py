"""Assemble a separate inference directory from locally retrained checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from afas.lattice import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs/trained")
    parser.add_argument("--ppo", type=Path, default=ROOT / "checkpoints",
                        help="Folder containing policy.onnx and deploy_meta.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/refit")
    args = parser.parse_args()
    files = json.loads((ROOT / "checkpoints/manifest.json").read_text())["files"]
    paths = {name: (args.weights if name.endswith(".npz") else args.ppo) / name for name in files}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, path in paths.items():
        dest = args.output / name
        shutil.copyfile(path, dest)
        hashes[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps({"files": hashes}, indent=2), encoding="utf-8")
    print("Set AFAS_CHECKPOINTS to", args.output)


if __name__ == "__main__":
    main()
