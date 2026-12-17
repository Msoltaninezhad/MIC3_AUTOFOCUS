"""Exhaustive paired evaluation on the interior starts of one complete split."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

from afas import network as net
from afas.catalog import MODELS, MOVES, seeds
from afas.lattice import ROOT, DATA, TRAIN, TEST, World, dataset
from afas.online import controller
from afas.spectral import THRESHOLD
from afas.verify_xy import XY, history_obs

OUTCOMES = np.array(["success", "wrong_stop", "timeout", "left_area"])
BUDGETS = (10, 15)


def ppo_scores(data, actor):
    """The PPO policy does not depend on the budget, so both costs use one trace."""
    values = data.raw[:, :2].cpu().numpy()
    bases, radii = data.base.cpu().numpy(), data.open[:, 0].cpu().numpy()
    regions = data.start_region.cpu().numpy()
    starts = data.start_offset.cpu().numpy()
    scores = np.full((len(starts), 2), 2, dtype=int)
    charges = np.tile(BUDGETS, (len(starts), 1))
    for i, (v, start) in enumerate(zip(regions, starts)):
        actor.reset()
        h = int(radii[v])
        side = 2*h + 1
        z, x, y = start + h
        delta = (0, 0, 0)
        for t in range(1, 16):
            idx = bases[v] + (z * side + x) * side + y
            delta = actor.from_features(np.exp(values[idx]), delta)
            if delta is None:
                code = int((z, x, y) != (h, h, h))
                break
            if t == 15:
                code = 2
                break
            z, x, y = z + delta[0], x + delta[1], y + delta[2]
            if min(z, x, y) < 0 or max(z, x, y) >= side:
                code = 3
                t += 1
                break
        for j, b in enumerate(BUDGETS):
            if t <= b:
                scores[i, j], charges[i, j] = code, t
    return {b: (scores[:, j], charges[:, j]) for j, b in enumerate(BUDGETS)}


class Votes:
    """Evaluate the same 600 trees as the streaming controller, in parallel."""
    def __init__(self, forest, device):
        self.depth = int(forest.data["depth"])
        for key in ("cols", "roots", "left", "right", "cuts", "values"):
            x = torch.as_tensor(forest.data[key], device=device)
            setattr(self, key, x if x.is_floating_point() else x.long())

    def __call__(self, pair):
        rows = torch.arange(len(pair), device=pair.device)[:, None]
        nodes = self.roots[None, :]
        for _ in range(self.depth):
            go_left = pair[rows, self.cols[nodes]] <= self.cuts[nodes]
            nodes = torch.where(go_left, self.left[nodes], self.right[nodes])
        return self.values[nodes].reshape(-1, 3, 200, 3).mean(2).float()


def rollout(data, key, actor, forest, sl, budget):
    dev = data.device
    reg, start = data.start_region[sl], data.start_offset[sl]
    n = len(reg)
    history = key == "M02-AO"
    world = World(reg, start, torch.ones_like(start), torch.zeros(n, device=dev, dtype=torch.bool),
                  torch.zeros(n, device=dev, dtype=torch.long), data.open[reg], randomised=True)
    pos = start.clone()
    codes = torch.full_like(reg, 2)
    images = torch.full_like(reg, budget)
    alive = torch.ones(n, device=dev, dtype=torch.bool)
    rel = torch.zeros(n, budget, 3, device=dev, dtype=torch.long)
    moves = net.MOVES12.to(dev)
    xy = XY(n, dev)
    if history:
        hist = torch.zeros(n, 4, 24, device=dev)
        actions = torch.zeros_like(rel[:, :, 0])
        mean, scale = (torch.as_tensor(x, device=dev) for x in (actor.mean, actor.scale))
    else:
        tok = torch.zeros(n, budget, 240, device=dev)
        floor = torch.zeros(n, budget, device=dev)
    cache = None
    for t in range(budget):
        j = max(t - 1, 0)
        rel[:, t] = pos - start
        delta = rel[:, t] - rel[:, j]
        spectrum, noise, idx = data.observe(world, pos)
        cur = data.raw[idx]
        if forest is not None and t:
            stride = delta.sum(1, keepdim=True)
            slope = (cur - previous) / stride.masked_fill(stride == 0, 1)
            q = forest(torch.cat([cur, slope, delta], dim=1).float())
        if history:
            if t == 0:
                act = torch.full_like(reg, 2)
            else:
                matched = (rel[:, :t] == rel[:, t:t+1]).all(-1)
                departures = torch.zeros(n, 13, device=dev)
                departures.scatter_add_(1, actions[:, :t], matched.float())
                hist, obs = history_obs(cur, previous, delta, q, hist, mean, scale,
                                        departures[:, :12].clamp(max=1))
                act = actor.net(obs.float()).argmax(1)
        else:
            tok[:, t], floor[:, t] = spectrum, noise
            x = net.features_last(tok, floor, t)
            if forest is not None:
                aux = (q.flatten(1) - 1/3)*3 if t else torch.zeros(n, 9, device=dev)
                x = torch.cat([x, aux[:, None]], -1)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=actor.bf16):
                logits, cache = actor.net.step(x, rel[:, t:t+1], rel[:, j:j+1], t, cache, budget)
            p = logits.float().softmax(-1)
            cls, inside = net.class_of(rel[:, t])
            stop = inside & (p.gather(1, cls[:, None])[:, 0] >= THRESHOLD)
            act = torch.where(stop, 12, actor.planner.choose(p, rel[:, t]))
        previous = cur
        if forest is not None:
            act = xy.choose(act, cur[:, 0], t, budget)
        if history:
            actions[:, t] = act
        stopped = alive & (act == 12)
        codes = torch.where(stopped, (pos != 0).any(1).long(), codes)
        images = torch.where(stopped, t + 1, images)
        alive = alive & ~stopped
        nxt = pos + moves[act.clamp(max=11)]
        left = alive & (nxt.abs() > world.lim).any(1) & (t+2 <= budget)
        codes = torch.where(left, 3, codes)
        images = torch.where(left, t+2, images)
        alive = alive & ~left
        pos = torch.where(alive[:, None], nxt, pos)
    return torch.stack([codes, images], dim=1)


@torch.inference_mode()
def evaluate(data, key, seed, batch=4096):
    actor = controller(key, seed, data.device)
    if key == "M00":
        return ppo_scores(data, actor)
    actor.net.to(data.device)
    forest = Votes(actor.forest, data.device) if hasattr(actor, "forest") else None
    result = {}
    for budget in BUDGETS:
        blocks = [rollout(data, key, actor, forest, slice(i, i + batch), budget)
                  for i in range(0, len(data.start_region), batch)]
        result[budget] = torch.cat(blocks).cpu().numpy().T
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["familiar", "external"], required=True)
    parser.add_argument("--model", choices=MODELS, help="Omit to evaluate all four")
    parser.add_argument("--features", type=Path, default=DATA / "features")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/evaluation")
    parser.add_argument("--strict", action="store_true", help="Fail on any episode or regional difference")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("Use a BF16-capable GPU or --device cpu")
    vols = TRAIN if args.split == "familiar" else TEST
    data = dataset(vols, torch.device(args.device), features=args.features)
    starts = data.start_offset.cpu().numpy()
    volumes = np.array(vols)[data.start_region.cpu().numpy()]
    if len(starts) != (25346 if args.split == "familiar" else 29160):
        raise ValueError("Incomplete benchmark")
    ref = pd.read_csv(ROOT / "results/regions.csv")
    args.output.mkdir(exist_ok=True, parents=True)
    mismatch = 0
    episode_diffs = 0
    for key in ([args.model] if args.model else MODELS):
        for seed in seeds(key):
            scores = evaluate(data, key, seed, args.batch)
            for budget, (status, costs) in scores.items():
                rows = pd.DataFrame(dict(volume=volumes, start_z=starts[:, 0], start_x=starts[:, 1],
                                         start_y=starts[:, 2], outcome=OUTCOMES[status], images=costs))
                rows.to_csv(args.output / f"{args.split}_{key}_{seed}_{budget}.csv.gz", index=False)
                means = rows.assign(exact=(status == 0)*100, wrong=(status == 1)*100).groupby("volume")[
                    ["exact", "wrong", "images"]].mean()
                selected = ref[(ref.model == key) & (ref.seed == seed) &
                               (ref.split == args.split) & (ref.budget == budget)]
                expected = selected.set_index("volume", verify_integrity=True).loc[vols, means.columns]
                diff = ~np.isclose(means, expected, atol=1e-8, rtol=0)
                count = diff.any(axis=1).sum()
                with np.load(ROOT / "results/episodes.npz", allow_pickle=False) as saved:
                    reference = saved[f"{args.split}_{key}_{seed}_{budget}"]
                differing = np.any(reference != np.column_stack([status, costs]), axis=1).sum()
                episode_diffs += differing
                print(key, seed, budget, f"{means.exact.mean():.4f}%", "regions differing:", count,
                      "episodes differing:", differing, flush=True)
                mismatch += count
    if args.strict and (mismatch or episode_diffs):
        raise SystemExit(f"{mismatch} regional differences, {episode_diffs} episode differences")


if __name__ == "__main__":
    main()
