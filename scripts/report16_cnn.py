"""Report 16 primary CNN fits. Seed-first, resumable, with nested STOP calibration."""

import argparse
import hashlib
import json
import os
import runpy
import sys
import time
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mic3 import data, upstream
from mic3.afas_cnn import AFASNet, AXES, Observations, POLAR, frame_manifest, read_pixels

helpers = runpy.run_path(str(Path(__file__).with_name("07_train_afas_cnn.py")))
EPOCHS, DRAWS, BATCH = 10, 8192, 32
RECALL = 0.8


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, contents):
    tmp = path.with_suffix(".tmp")
    torch.save(contents, tmp)
    tmp.replace(path)


class RecordedViews:
    """Cache only raw pixels/features globally. Each fit indexes approved groups explicitly."""

    def __init__(self, table, folds):
        self.folds = folds
        self.frames = pd.concat([frame_manifest(f["val"], table) for f in folds], ignore_index=True)
        self.frame_fold = np.concatenate([np.full(self.frames.volume.isin(f["val"]).sum(), f["fold"])
                                          for f in folds])
        self.device = torch.device("cuda")
        n = len(self.frames)
        self.pixels = torch.empty((n, 1, 388, 388), dtype=torch.uint8, device=self.device)
        paths = [data.frame_path(r.volume, r.filename) for r in self.frames.itertuples()]
        for i in range(0, n, 64):
            self.pixels[i:i+64] = torch.stack([read_pixels(p) for p in paths[i:i+64]])
        self.polar = torch.tensor(self.frames[list(POLAR)].to_numpy(), dtype=torch.float32)
        self.corrections = torch.tensor(-self.frames[list(AXES)].to_numpy(), dtype=torch.long)
        self.polar_gpu = self.polar.cuda()
        self.corrections_gpu = self.corrections.cuda()
        self.views = {}
        for arm in ("pair", "triplet"):
            ids, moves = [], []
            for f in folds:
                indices = np.flatnonzero(self.frame_fold == f["fold"])
                subset = Observations(self.frames.iloc[indices], f"focus-{arm}")
                ids.append(torch.as_tensor(indices)[subset.indices])
                moves.append(subset.moves)
            ids, moves = torch.cat(ids), torch.cat(moves)
            assert (self.frame_fold[ids.numpy()] == self.frame_fold[ids[:, :1].numpy()]).all()
            self.views[arm] = ids, moves, ids.cuda(), moves.cuda()
        assert torch.equal(self.views["pair"][0], self.views["triplet"][0][:, :2])
        print(f"Cached {n} raw frames and matched views.", flush=True)

    def fold_ids(self, groups, arm):
        ids = self.views[arm][0]
        frame_mask = np.isin(self.frame_fold, groups)
        return torch.from_numpy(np.flatnonzero(frame_mask[ids[:, 0].numpy()]))

    def volumes(self, groups):
        return sorted(v for f in self.folds if f["fold"] in groups for v in f["val"])

    @torch.inference_mode()
    def predict(self, model, arm, group, targets_only=False):
        model.eval()
        obs = self.fold_ids([group], arm)
        ids, moves, _, _ = self.views[arm]
        if targets_only:
            obs = obs[self.corrections[ids[obs, 0]].abs().sum(1) == 0]
        frames, inverse = torch.unique(ids[obs], return_inverse=True)
        encoded = torch.cat([model.encoder(self.pixels[ix.cuda()].float() / 255.0)
                             for ix in frames.split(96)])
        offsets, scores = [], []
        for local, rows in zip(inverse.split(512), obs.split(512)):
            logits, stop = model.from_embeddings(encoded[local.cuda()], self.polar_gpu[ids[rows].cuda()],
                                                  moves[rows].cuda())
            offsets.append(logits.argmax(-1).cpu().numpy() - model.radius)
            scores.append(stop.sigmoid().cpu().numpy())
        centres = ids[obs, 0].numpy()
        pred = self.frames.iloc[centres][["volume", "filename", *AXES]].reset_index(drop=True)
        pred[["flank_dz", "flank_dx", "flank_dy"]] = moves[obs, 0].numpy()
        pred[["pred_z", "pred_x", "pred_y"]] = np.concatenate(offsets)
        pred["stop_score"] = np.concatenate(scores)
        return pred


def fit(cache, arm, seed, groups, epochs, on_epoch):
    torch.manual_seed(seed)
    stats = cache.polar[np.isin(cache.frame_fold, groups)].clamp_min(1e-30).log()
    model = AFASNet(5, stats.mean(0), stats.std(0).clamp_min(1e-5)).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    ids, _, ids_gpu, moves_gpu = cache.views[arm]
    obs = cache.fold_ids(groups, arm)
    subset = SimpleNamespace(indices=ids[obs], frames=cache.frames, corrections=cache.corrections)
    sampler = helpers["train_sampler"](subset, DRAWS, seed)
    for epoch in range(1, epochs + 1):
        model.train()
        draw = obs[list(sampler)].cuda()
        loss_sum = torch.zeros((), device="cuda")
        for rows in draw.split(BATCH):
            ix = ids_gpu[rows]
            true = cache.corrections_gpu[ix[:, 0]]
            opt.zero_grad(set_to_none=True)
            logits, stop = model(cache.pixels[ix], cache.polar_gpu[ix], moves_gpu[rows])
            loss = F.cross_entropy(logits.transpose(1, 2), true + 5)
            loss = loss + F.binary_cross_entropy_with_logits(stop, true.eq(0).all(1).float())
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        on_epoch(model, epoch, loss_sum.item() * BATCH / DRAWS)
    return model


def inner_fit(cache, arm, seed, excluded, root):
    """One fit can supply two folds' calibration records without fitting on either."""
    i, j = excluded
    path = root / "inner" / f"exclude_{i}_{j}.json"
    if path.exists():
        return json.loads(path.read_text())
    groups = sorted(set(range(5)) - set(excluded))
    records = {str(k): [] for k in excluded}
    def record(model, epoch, loss):
        for k, outer in ((i, j), (j, i)):
            official_inner = k == (outer + 1) % 5
            pred = cache.predict(model, arm, k, targets_only=not official_inner)
            target = pred[pred[list(AXES)].eq(0).all(axis=1)]
            row = {"epoch": epoch, "train_loss": loss, "target_volumes": target.volume.tolist(),
                   "target_scores": target.stop_score.tolist()}
            if official_inner:
                cutoff = helpers["stop_threshold"](pred, RECALL)
                _, summary = helpers["summarize"](pred, cutoff)
                row.update(summary)
            records[str(k)].append(row)
    fit(cache, arm, seed, groups, EPOCHS, record)
    save_json(path, records)
    return records


def refit(cache, arm, seed, outer, root, table_hash):
    dest = root / f"fold{outer}"
    if (dest / "metrics.json").exists():
        return
    groups = sorted(set(range(5)) - {outer})
    heldout_records = {}
    for k in groups:
        rec = inner_fit(cache, arm, seed, tuple(sorted((outer, k))), root)
        heldout_records[k] = rec[str(k)]
    inner = (outer + 1) % 5
    best = min(heldout_records[inner], key=lambda r: (r["one_step_false_stop"], r["offset_mae_steps"]))
    epoch = best["epoch"]
    # Each score below was produced without fitting on the scored group or outer fold.
    calibration = []
    for k in groups:
        row = heldout_records[k][epoch - 1]
        calibration.extend(zip(row["target_volumes"], row["target_scores"]))
    target = pd.DataFrame(calibration, columns=["volume", "stop_score"])
    target[list(AXES)] = 0
    assert sorted(target.volume.unique()) == cache.volumes(groups)
    threshold = helpers["stop_threshold"](target, RECALL)
    history = []
    model = fit(cache, arm, seed, groups, epoch,
                lambda m, e, loss: history.append({"epoch": e, "loss": loss}))
    dest.mkdir(parents=True, exist_ok=True)
    config = {"protocol": f"focus-{arm}", "radius": 5, "seed": seed, "fold": outer,
              "duration_selection_validation": cache.volumes([inner]),
              "splits": {"train": cache.volumes(groups), "test": cache.volumes([outer])},
              "calibration": "cross-fitted on 32 outer-training regions at selected epoch",
              "target_recall": RECALL, "polar_columns": list(POLAR), "table_sha256": table_hash,
              "upstream_revision": upstream.PINS["sem_fastgym"]["revision"],
              "epochs": epoch, "draws_per_epoch": DRAWS, "batch_size": BATCH, "lr": 0.001}
    save_checkpoint(dest / "model.pt", {"config": config, "state": model.state_dict(),
                                        "epoch": epoch, "stop_threshold": threshold})
    pred = cache.predict(model, arm, outer)
    regions, macro = helpers["summarize"](pred, threshold)
    pred.to_csv(dest / "predictions.csv.gz", index=False)
    regions.to_csv(dest / "per_region.csv", index=False)
    save_json(dest / "metrics.json", {"config": config, "threshold": threshold, "macro": macro,
                                      "refit_history": history})
    print(f"Final {arm} seed {seed} fold {outer}, {epoch} epochs, "
          f"recall {macro['target_recall']:.3f}, near false STOP {macro['one_step_false_stop']:.3f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.table.read_bytes()).hexdigest()
    folds = data.load_folds()
    groups = [set(f["val"]) for f in folds]
    assert [f["fold"] for f in folds] == list(range(5))
    assert len(set.union(*groups)) == 40 and all(len(g) == 8 for g in groups)
    assert all(set(f["train"]) == set.union(*groups) - set(f["val"]) for f in folds)
    config = {"table_sha256": digest, "folds": folds, "seeds": [0, 1, 2],
              "arms": ["pair", "triplet"], "epochs": EPOCHS, "draws": DRAWS,
              "batch": BATCH, "recall": RECALL, "torch": str(torch.__version__),
              "gpu": torch.cuda.get_device_name(0),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path = args.output / "run.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Existing output was created with a different configuration")
    save_json(path, config)
    cache = RecordedViews(args.table, folds)
    for seed in config["seeds"]:
        for outer in range(5):
            for arm in config["arms"]:
                root = args.output / f"seed{seed}" / arm
                t = time.monotonic()
                refit(cache, arm, seed, outer, root, digest)
                print(f"{seed}/{outer}/{arm}: {time.monotonic()-t:.1f} s", flush=True)


if __name__ == "__main__":
    main()
