"""Tests require no downloaded data, external network or GPU."""
import json
import unittest

import cv2
import numpy as np
import pandas as pd
import torch

from afas.catalog import MOVES, MODELS, seeds
from afas.miqa import _verify_xy
from afas.network import class_of
from afas.online import controller, episode
from afas.verify_xy import XY
from verify import RESULTS, summarise, verified


class TestSubmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        # Numerical fixture for control flow only. No specimen pixels are embedded.
        cls.frame = np.random.default_rng(325).integers(0, 256, (388, 388), dtype="u1")
        cls.grid = np.broadcast_to(cls.frame, (13, 13, 13, 388, 388))

    def test_six_frozen_configurations(self):
        count = 0
        for model in MODELS:
            for seed in seeds(model):
                with self.subTest(model=model, seed=seed):
                    policy = controller(model, seed)
                    first = episode(policy, self.grid, (1, 0, -2), 3)
                    second = episode(policy, self.grid, (1, 0, -2), 3)
                    self.assertEqual(first["actions"], second["actions"])
                    self.assertTrue(1 <= first["images"] <= 3)
                    self.assertIn(first["outcome"], ("timeout", "wrong_stop", "left_area"))
                    self.assertTrue(all(0 <= int(k) <= 12 for k in first["actions"].split()))
                    count += 1
        self.assertEqual(count, 6)

    def test_validate_starts(self):
        big = np.broadcast_to(self.frame, (15, 15, 15, 388, 388))
        for axis in range(3):
            for sign in (-1, 1):
                start = [0, 0, 0]
                start[axis] = 6 * sign
                with self.assertRaises(ValueError):
                    episode(None, big, start)
        _, inside = class_of(torch.tensor([[5, -5, 5], [-6, 0, 0]]))
        self.assertEqual(inside.tolist(), [True, False])

    def test_xy_and_reservation(self):
        # Both algorithms must visit +1, -1 and return to the winning position.
        for scores in ([3, 1, 2, 3, 1, 2, 3], [1, 3, 2, 3, 4, 2, 4], [1, 2, 3, 4, 5]):
            check = _verify_xy(scores[0])
            move = next(check)
            online = [MOVES.index(move)]
            for score in scores[1:]:
                try:
                    online.append(MOVES.index(check.send(score)))
                except StopIteration:
                    online.append(12)
                    break
            xy = XY(1, "cpu")
            seq = [xy.choose(torch.tensor([12]), torch.tensor([s]), j, 7).item()
                   for j, s in enumerate(scores)]
            self.assertEqual(seq, online)
            self.assertEqual(seq[-1], 12)
        xy = XY(1, "cpu")
        self.assertEqual(xy.choose(torch.tensor([12]), torch.tensor([1.]), 0, 6).item(), 12)

    def test_charge_attempted_exit(self):
        class Move:
            def reset(self):
                pass

            def decide(self, pixels, applied, step, budget):
                return (2, 0, 0)
        end = episode(Move(), self.grid, (4, 0, 0), 3)
        self.assertEqual((end["images"], end["processed_frames"], end["outcome"]), (3, 2, "left_area"))
        self.assertEqual(episode(Move(), self.grid, (4, 0, 0), 2)["outcome"], "timeout")

    def test_slide_values(self):
        self.assertEqual(verified().model.tolist(), list(MODELS))

    def test_incomplete_or_duplicate_cases_fail(self):
        raw = pd.read_csv(RESULTS / "regions.csv")
        cpu = pd.read_csv(RESULTS / "cpu.csv")
        for bad in [raw.iloc[1:], pd.concat([raw, raw.iloc[:1]])]:
            with self.assertRaises(ValueError):
                summarise(bad, cpu)
        with self.assertRaises(ValueError):
            summarise(raw, cpu.iloc[1:])
        cpu.loc[0, "start_x"] += 1
        with self.assertRaises(ValueError):
            summarise(raw, cpu)

    def test_external_manifest(self):
        entries = pd.read_csv(RESULTS.parent / "data/external.csv")
        self.assertEqual((entries.volume.nunique(), entries.source.nunique(),
                          entries.material.nunique(), entries.donor.nunique()), (40, 13, 10, 4))
        pairs = json.loads((RESULTS.parent / "configs/training_pairs.json").read_text())
        self.assertEqual(len(pairs), 50)
        self.assertFalse(any(s.startswith("ext_") for row in pairs for s in row[:3]))


if __name__ == "__main__":
    unittest.main()
