"""Release checks for input validation, trace conventions and reusable training data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from afas import provenance
from afas.catalog import MOVES, MODELS
from afas.lattice import dataset
from afas.online import controller, episode, open_grid
from scripts.download_dataset import main as extract
from training.augment import featurize
from training.train import completed

ROOT = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_windows_capture(self):
        # The child process exercises the public CLI with a Windows pipe encoding.
        script = """
import sys
from unittest.mock import patch
import infer
sys.argv = ["infer.py", "infer.py", "--model", sys.argv[1], "--start", "0", "0", "0"]
with patch.object(infer, "controller"), patch.object(infer, "open_grid"), patch.object(infer, "episode", return_value={}):
    infer.main()
"""
        for key in ("M02-AO", "Pred-XY"):
            raw = subprocess.check_output(
                [sys.executable, "-B", "-c", script, key], cwd=ROOT,
                env={**os.environ, "PYTHONIOENCODING": "cp1252"},
            )
            self.assertEqual(json.loads(raw.decode("ascii"))["model"], MODELS[key])

    def test_twelve_signed_moves_and_last_image(self):
        frame = np.ones((388, 388), dtype="u1")
        grid = np.broadcast_to(frame, (13, 13, 13, 388, 388))

        class ReturnToCenter:
            def reset(self):
                pass

            def decide(self, pixels, applied, step, budget):
                return move if step == 1 else None

        for code, move in enumerate(MOVES, 1):
            axis, offset = divmod(code - 1, 4)
            expected = [0, 0, 0]
            expected[axis] = (-2, -1, 1, 2)[offset]
            self.assertEqual(move, tuple(expected))
            end = episode(ReturnToCenter(), grid, tuple(-v for v in move), 2)
            self.assertEqual((end["actions"], end["images"], end["outcome"]), (f"{code} 0", 2, "success"))

    def test_invalid_archive_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "incomplete.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("README.md", "partial dataset")
            with self.assertRaisesRegex(ValueError, "volumes.csv"):
                extract(["--local-zip", str(archive), "--dest", tmp])
            self.assertFalse((Path(tmp) / "README.md").exists())

    def test_augmentation_rejects_bad_inputs(self):
        for x in (np.ones((2, 13)), np.zeros((2, 14)), np.full((2, 14), np.nan)):
            with self.assertRaises(ValueError):
                featurize(x)

    def test_feature_identity_and_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "ext_01.npz"
            n = 13 ** 3
            np.savez(dest, raw=np.zeros((n, 20)), floor=np.zeros(n), tok=np.zeros((n, 15, 16)))
            provenance.record(dest, {"version": 1})
            self.assertEqual(provenance.check(dest, {"version": 1}), provenance.digest(dest))
            with self.assertRaises(ValueError):
                provenance.check(dest, {"version": 2})
            data = dataset(["ext_01"], torch.device("cpu"), features=Path(tmp))
            self.assertEqual(data.raw.shape, (n, 20))
            dest.write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                dataset(["ext_01"], torch.device("cpu"), features=Path(tmp))

    def test_completion_requires_same_export_and_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "hybrid"
            out.mkdir()
            export = out.with_suffix(".npz")
            self.assertFalse(completed(out, {}))
            np.savez(export, a=np.ones(1))
            (out / "completed.json").write_text(json.dumps({
                "inputs": {}, "export_sha256": provenance.digest(export),
            }))
            self.assertTrue(completed(out, {}))
            with self.assertRaises(ValueError):
                completed(out, {"max_updates": 1000})
            export.unlink()
            with self.assertRaisesRegex(ValueError, "missing or changed"):
                completed(out, {})

    @unittest.skipUnless(os.environ.get("AFAS_EXTERNAL_GRIDS"), "Requires external grid ext_03")
    def test_hybrid_reservation_on_external_grid(self):
        grid = open_grid(Path(os.environ["AFAS_EXTERNAL_GRIDS"]) / "ext_03.npy")
        policy = controller("Pred-XY")
        for budget, count, suffix in ((12, 7, "0"), (13, 13, "7 5 7 11 9 11 0")):
            end = episode(policy, grid, (0, -3, 4), budget)
            self.assertEqual((end["outcome"], end["images"]), ("success", count))
            self.assertEqual(end["actions"], "10 9 10 6 8 8 " + suffix)

