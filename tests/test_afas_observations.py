"""Targeted sign, split-input and identifiability checks for Claude's review."""

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from mic3.afas_cnn import AFASNet, AXES, POLAR, Observations


def small_grid():
    rows = []
    for z, x, y in product(range(-2, 3), repeat=3):
        rows.append({"volume": "demo", "filename": f"{z}_{x}_{y}.png",
                     "iz": z, "ix": x, "iy": y, **dict.fromkeys(POLAR, 1.0)})
    return pd.DataFrame(rows)


class ObservationTests(unittest.TestCase):
    def test_frozen_frame_cache_matches_direct_inference(self):
        torch.manual_seed(1)
        net = AFASNet(5, torch.zeros(len(POLAR)), torch.ones(len(POLAR))).eval()
        frames = torch.randint(256, (5, 1, 388, 388), dtype=torch.uint8)
        ids = torch.tensor([[0, 1, 2], [3, 4, 0]])
        polar = torch.rand(2, 3, len(POLAR)) + 0.1
        moves = torch.tensor([[[1., 0, 0], [-1., 0, 0]]] * 2)
        with torch.inference_mode():
            direct = net(frames[ids], polar, moves)
            embeddings = net.encoder(frames.float() / 255)
            cached = net.from_embeddings(embeddings[ids], polar, moves)
        for expected, actual in zip(direct, cached):
            torch.testing.assert_close(actual, expected)

    def test_matched_focus_examples(self):
        frames = small_grid()
        pair = Observations(frames, "focus-pair")
        triple = Observations(frames, "focus-triplet")
        torch.testing.assert_close(pair.indices, triple.indices[:, :2])
        torch.testing.assert_close(pair.moves, triple.moves[:, :1])
        positions = frames[list(AXES)].to_numpy()
        ids = triple.indices.numpy()
        flank_offsets = positions[ids[:, 1:]] - positions[ids[:, :1]]
        np.testing.assert_array_equal(flank_offsets, triple.moves.numpy())
        np.testing.assert_array_equal(flank_offsets.sum(axis=1), 0)

    def test_all_legal_previous_moves_and_correction_label(self):
        frames = small_grid()
        dataset = Observations(frames, "action-pair")
        moves = dataset.moves[:, 0].numpy()
        self.assertEqual(len(np.unique(moves, axis=0)), 12)
        i = 0
        centre = frames.iloc[int(dataset.indices[i, 0])][list(AXES)].to_numpy(dtype=int)
        with patch("mic3.afas_cnn.read_pixels", return_value=torch.zeros(1, 388, 388,
                                                                       dtype=torch.uint8)):
            images, polar, relative, label = dataset[i]
        self.assertEqual(tuple(images.shape), (2, 1, 388, 388))
        self.assertEqual(tuple(polar.shape), (2, len(POLAR)))
        np.testing.assert_array_equal(relative.numpy()[0], moves[i])
        np.testing.assert_array_equal(label.numpy(), -centre)


if __name__ == "__main__":
    unittest.main()
