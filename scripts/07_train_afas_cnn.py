"""Train or independently evaluate a whole-image AFAS CNN. See 05_CNN_review.md."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mic3 import data, upstream
from mic3.afas_cnn import AFASNet, AXES, Observations, POLAR, PROTOCOLS, frame_manifest


def partitions(fold, holdout_date):
    manifest = pd.read_csv(upstream.data_dir() / "volumes.csv").set_index("volume_id")
    dates = manifest.acquired_date.astype(str)
    if holdout_date:
        if holdout_date not in set(dates):
            raise ValueError(f"Unknown date {holdout_date}")
        test = list(dates.index[dates == holdout_date])
        available = dates[dates != holdout_date]
        remaining_dates = sorted(available.unique())
        if len(remaining_dates) < 3:
            raise ValueError("Date validation requires at least three remaining dates")
        n = len(remaining_dates)
        inner_dates = [remaining_dates[n // 4], remaining_dates[3 * n // 4]]
        validation_mask = available.isin(inner_dates)
        valid = list(available.index[validation_mask])
        train = list(available.index[~validation_mask])
    else:
        plans = data.load_folds()
        plan = next((p for p in plans if p["fold"] == fold), None)
        if plan is None:
            raise ValueError(f"Unknown region fold {fold}")
        test = plan["val"]
        valid = plans[(plans.index(plan) + 1) % len(plans)]["val"]
        train = sorted(set(plan["train"]) - set(valid))
    splits = {"train": sorted(train), "validation": sorted(valid), "test": sorted(test)}
    if not all(splits.values()) or sum(map(len, splits.values())) != len(set(train + valid + test)):
        raise ValueError("Invalid group partition")
    return splits


def make_loader(dataset, args, sampler=None):
    return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      pin_memory=torch.cuda.is_available())


def train_sampler(dataset, draws, seed):
    centres = dataset.indices[:, 0].numpy()
    distance = dataset.corrections[centres].abs().sum(dim=1).numpy()
    strata = pd.DataFrame({"volume": dataset.frames.volume.to_numpy()[centres],
                           "zone": np.minimum(distance, 2)})
    counts = strata.groupby(["volume", "zone"]).zone.transform("size")
    # Each region contributes equally within each of target, one step and farther.
    masses = strata.zone.map({0: 0.1, 1: 0.3, 2: 0.6})
    weights = (masses / counts).to_numpy()
    return WeightedRandomSampler(weights, draws, replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def predictions(model, loader, device):
    model.eval()
    offsets, scores = [], []
    for images, polar, moves, _ in loader:
        logits, stop = model(images.to(device), polar.to(device), moves.to(device))
        offsets.append(logits.argmax(dim=-1).cpu().numpy() - model.radius)
        scores.append(stop.sigmoid().cpu().numpy())
    dataset = loader.dataset
    ids = dataset.indices[:, 0].numpy()
    result = dataset.frames.iloc[ids][["volume", "filename", *AXES]].reset_index(drop=True)
    result["stop_score"] = np.concatenate(scores)
    result[["pred_z", "pred_x", "pred_y"]] = np.concatenate(offsets)
    result[["flank_dz", "flank_dx", "flank_dy"]] = dataset.moves[:, 0].numpy()
    return result


def stop_threshold(pred, recall):
    target = pred.loc[pred[list(AXES)].abs().sum(axis=1) == 0].sort_values(
        "stop_score", ascending=False)
    if target.volume.nunique() != pred.volume.nunique():
        raise ValueError("Missing validation target for at least one group")
    weights = 1 / target.groupby("volume").volume.transform("size")
    rank = np.searchsorted((weights / weights.sum()).cumsum().to_numpy(), recall)
    return float(target.stop_score.iloc[min(rank, len(target) - 1)])


def summarize(pred, threshold):
    truth = -pred[list(AXES)].to_numpy()
    delta = pred[["pred_z", "pred_x", "pred_y"]].to_numpy() - truth
    dist = np.abs(truth).sum(axis=1)
    stop = pred.stop_score.to_numpy() >= threshold
    report = []
    for volume, subset in pred.groupby("volume", sort=True):
        i = subset.index.to_numpy()
        row = {"volume": volume, "views_scored": len(i),
               "offset_mae_steps": float(np.abs(delta[i]).mean()),
               "all_three_offsets_exact": float((delta[i] == 0).all(axis=1).mean()),
               "target_recall": float(stop[i[dist[i] == 0]].mean()),
               "one_step_false_stop": float(stop[i[dist[i] == 1]].mean()),
               "off_target_false_stop": float(stop[i[dist[i] != 0]].mean())}
        for axis, name in enumerate(("z", "x", "y")):
            near = i[(dist[i] == 1) & (truth[i, axis] != 0)]
            row[f"one_step_false_stop_{name}"] = float(stop[near].mean())
        report.append(row)
    groups = pd.DataFrame(report)
    macro = groups.drop(columns=["volume", "views_scored"]).mean().to_dict()
    return groups, macro


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(args, device):
    splits = partitions(args.fold, args.holdout_date)
    frames = frame_manifest(splits["train"], args.table)
    train_set = Observations(frames, args.protocol)
    valid_set = Observations(frame_manifest(splits["validation"], args.table), args.protocol)
    stats = train_set.polar.clamp_min(1e-30).log()
    radius = 5  # Fixed output vocabulary for the released 7-, 9- and 11-point grids.
    if train_set.corrections.abs().max().item() > radius:
        raise ValueError("Training labels exceed the SEM-FASTGym V1 offset vocabulary")
    model = AFASNet(radius, stats.mean(0), stats.std(0).clamp_min(1e-5)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_loader = make_loader(train_set, args, train_sampler(train_set, args.draws, args.seed))
    valid_loader = make_loader(valid_set, args)
    config = {"protocol": args.protocol, "radius": radius, "seed": args.seed, "splits": splits,
              "fold": None if args.holdout_date else args.fold, "holdout_date": args.holdout_date,
              "target_recall": args.target_recall, "polar_columns": list(POLAR),
              "upstream_revision": upstream.PINS["sem_fastgym"]["revision"],
              "table_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
              "epochs": args.epochs, "draws_per_epoch": args.draws, "lr": args.lr,
              "batch_size": args.batch_size, "torch_version": str(torch.__version__)}
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", config)
    history = []
    best = None
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        for images, polar, moves, offsets in train_loader:
            offsets = offsets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, stop = model(images.to(device), polar.to(device), moves.to(device))
            offset_loss = F.cross_entropy(logits.transpose(1, 2), offsets + radius)
            stop_loss = F.binary_cross_entropy_with_logits(stop, (offsets == 0).all(dim=1).float())
            loss = offset_loss + stop_loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(offsets)
        pred = predictions(model, valid_loader, device)
        threshold = stop_threshold(pred, args.target_recall)
        _, summary = summarize(pred, threshold)
        row = {"epoch": epoch, "train_loss": loss_sum / args.draws, "threshold": threshold,
               "seconds": time.perf_counter() - t0, **summary}
        history.append(row)
        print(json.dumps(row), flush=True)
        # Compare epochs at the same requested inner-validation target recall.
        score = (summary["one_step_false_stop"], summary["offset_mae_steps"])
        if best is None or score < best:
            best = score
            tmp = args.output / "best.tmp"
            torch.save({"config": config, "state": model.state_dict(), "epoch": epoch,
                        "stop_threshold": threshold}, tmp)
            tmp.replace(args.output / "best.pt")
        pd.DataFrame(history).to_csv(args.output / "validation_history.csv", index=False)


def evaluate(args, device):
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = ckpt["config"]
    if hashlib.sha256(args.table.read_bytes()).hexdigest() != config["table_sha256"]:
        raise ValueError("Feature table differs from the training input")
    model = AFASNet(config["radius"], torch.zeros(len(POLAR)), torch.ones(len(POLAR)))
    model.load_state_dict(ckpt["state"])
    frames = frame_manifest(config["splits"]["test"], args.table)
    dataset = Observations(frames, config["protocol"])
    pred = predictions(model.to(device), make_loader(dataset, args), device)
    groups, macro = summarize(pred, ckpt["stop_threshold"])
    args.output.mkdir(parents=True, exist_ok=False)
    pred.to_csv(args.output / "predictions.csv.gz", index=False)
    groups.to_csv(args.output / "per_region.csv", index=False)
    write_json(args.output / "scores.json", {"macro": macro, "epoch": ckpt["epoch"],
                                            "threshold": ckpt["stop_threshold"],
                                            "test_volumes": config["splits"]["test"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    scoring = commands.add_parser("evaluate")
    for p in (training, scoring):
        p.add_argument("--table", type=Path, default=data.TABLE)
        p.add_argument("--output", type=Path, required=True, help="New directory for this run")
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    training.add_argument("--protocol", choices=PROTOCOLS, required=True)
    split = training.add_mutually_exclusive_group()
    split.add_argument("--fold", type=int, default=0)
    split.add_argument("--holdout-date")
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--epochs", type=int, default=10)
    training.add_argument("--draws", type=int, default=8192)
    training.add_argument("--lr", type=float, default=0.001)
    training.add_argument("--target-recall", type=float, default=0.8)
    scoring.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Choose positive batch size and nonnegative worker count")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if args.command == "train":
        if min(args.epochs, args.draws, args.lr) <= 0 or not 0 < args.target_recall <= 1:
            parser.error("Training sizes and rate must be positive, and target recall in (0,1]")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        train(args, torch.device(args.device))
    else:
        evaluate(args, torch.device(args.device))


if __name__ == "__main__":
    main()
