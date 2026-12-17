"""Fit the three shared direction heads, history policy and cross-fitted hybrid inputs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import torch

from afas.catalog import MOVES
from afas import provenance
from afas.lattice import ROOT, TRAIN, DATA
from afas.miqa import history_network

STEPS = np.array([-2, -1, 1, 2])
AXES = np.repeat(np.arange(3), 4)
DELTA = np.tile(STEPS, 3)
SEED = 20261216
HISTORY = 4
STOP, PROBE = 12, 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = ["iz", "ix", "iy"]
FOLDS = json.loads((ROOT / "configs/folds_cv5.json").read_text())["folds"]
FOLD_OF = {v: f["fold"] for f in FOLDS for v in f["val"]}
EXPORT = ROOT / "outputs" / "trained"


# Oracle from SEM-FASTGym baselines/imitation.py (MIT). Used only for training.
AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}
def oracle_action(index, center) -> int:
    offset = [c - i for i, c in zip(index, center)]
    if not any(offset):
        return 0
    axis = int(np.argmax(np.abs(offset)))
    d = offset[axis]
    neg_c, neg_f, pos_f, pos_c = AXIS_ACTIONS[axis]
    if d > 0:
        return pos_c if d >= 2 else pos_f
    return neg_c if d <= -2 else neg_f

def grid(features, dataset):
    """Preserve the acquisition order in each upstream label CSV before sampling."""
    frames, tables = [], []
    for v in TRAIN:
        provenance.check(features / (v + ".npz"))
        labels = pd.read_csv(dataset / v / "dataset_labels.csv")[LABELS].assign(volume=v)
        with np.load(features / (v + ".npz")) as z:
            raw = z["raw"]
        n = round(len(raw)**(1/3))
        xyz = labels[LABELS].to_numpy(dtype=int) + n//2
        if len(xyz) != (n - 4)**3 or len(np.unique(xyz, axis=0)) != len(xyz):
            raise ValueError(f"Incomplete labels for {v}")
        frames.append(raw[np.ravel_multi_index(tuple(xyz.T), (n, n, n))])
        tables.append(labels)
    df = pd.concat(tables, ignore_index=True)
    F = np.concatenate(frames)
    coords, vol, nxt, end, _, X, lookup = pair_table(df, F)
    original = np.array([oracle_action(c, (0, 0, 0)) for c in coords])
    teacher = np.where(original == 0, STOP, original - 1)
    digest = hashlib.sha256(X.tobytes() + end.tobytes()).hexdigest()
    print("Pair matrix SHA256", digest, flush=True)
    # Preserve column-major float32 reductions used by the original feature table.
    return SimpleNamespace(coords=coords, vol=vol, nxt=nxt, end=end, X=X, lookup=lookup,
                           F=np.asfortranarray(F, dtype=np.float32), teacher=teacher)


def action(axis, signed_steps):
    return axis*4 + np.searchsorted(STEPS,signed_steps)


def pair_table(df, F):
    coords=df[list(LABELS)].to_numpy(dtype=int)
    vol=df.volume.to_numpy()
    index={(v,*c):i for i,(v,c) in enumerate(zip(vol,coords))}
    if len(index) != len(df):
        raise ValueError("Duplicate volume and Z, X, Y coordinates in measured labels")
    # Only measured displacements and images enter the models.
    nxt=np.empty((len(df),12),int)
    lo=df.groupby("volume")[list(LABELS)].transform("min").to_numpy()
    hi=df.groupby("volume")[list(LABELS)].transform("max").to_numpy()
    for act,(axis,step) in enumerate(zip(AXES,DELTA)):
        target=coords.copy()
        target[:,axis]=np.clip(coords[:,axis]+step,lo[:,axis],hi[:,axis])
        nxt[:,act]=[index[(v,*c)] for v,c in zip(vol,target)]
    valid=(coords[nxt,np.arange(3)[AXES]]-coords[:,AXES])==DELTA
    start,act=np.nonzero(valid)
    end=nxt[start,act]
    np.testing.assert_array_equal(vol[start],vol[end])
    d=DELTA[act]
    previous_move=np.eye(3)[AXES[act]]*d[:,None]
    # For +/-1 Z steps, the signed difference matches the original pair design.
    X=np.column_stack([F[end],(F[end]-F[start])/d[:,None],previous_move]).astype(np.float32)
    lookup=np.full((len(df),12),-1,dtype=int)
    lookup[end,act]=np.arange(len(end))
    if (lookup >= 0).sum() != len(end) or not np.isfinite(X).all():
        raise ValueError("Invalid transition lookup or nonfinite forest features")
    return coords,vol,nxt,end,act,X,lookup


def fit_heads(train,regions,X,coords,end,seed):
    rng=np.random.default_rng(SEED)
    chunks=[]
    for r in sorted(train):
        rows=np.flatnonzero(regions==r)
        chunks.append(rng.choice(rows,min(len(rows),2048),replace=False))
    tr=np.concatenate(chunks)
    xtr=X[tr]
    def axis(j):
        m = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=12, class_weight="balanced_subsample",
            n_jobs=1, random_state=seed))
        m.fit(xtr,-np.sign(coords[end[tr],j]))
        np.testing.assert_array_equal(m.classes_,[-1,0,1])
        return m
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(axis,range(3)))


def flatten(models):
    fields = defaultdict(list)
    offset = depth = 0
    roots = []
    if len(models) != 3:
        raise ValueError("Expected one forest per axis")
    for axis, model in zip("ZXY", models):
        if model.classes_.tolist() != [-1, 0, 1]:
            raise ValueError(f"{axis} forest has unexpected classes: {model.classes_}")
        if len(model[-1].estimators_) != 200 or model.n_features_in_ != 43:
            raise ValueError(f"{axis} forest must have 200 trees and 43 inputs")
        trees = model[-1].estimators_
        for item in trees:
            roots.append(offset)
            tree = item.tree_
            leaf = tree.children_left < 0
            cols, cuts = tree.feature.clip(0), tree.threshold
            left, right = tree.children_left, tree.children_right
            values = tree.value[:, 0, :]
            values = values / values.sum(1, keepdims=True)
            depth = max(depth, tree.max_depth)
            # Self-loops allow all trees to advance in parallel to maximum depth.
            here = np.arange(len(leaf))
            fields["cols"].append(cols.astype("i2"))
            fields["cuts"].append(cuts)
            fields["left"].append((offset + np.where(leaf, here, left)).astype("i4"))
            fields["right"].append((offset + np.where(leaf, here, right)).astype("i4"))
            fields["values"].append(values)
            offset += len(leaf)
    return dict(roots=np.asarray(roots, dtype="i4"), depth=depth,
                **{name: np.concatenate(parts) for name, parts in fields.items()})


def starts_for_training(g,ids,rng):
    groups=[]
    for r in np.unique(g.vol[ids]):
        v=ids[g.vol[ids]==r]
        near=v[np.abs(g.coords[v]).sum(axis=1)<=2]
        groups.extend([rng.choice(v,128,replace=False),near])
    return np.concatenate(groups)


def fit_network(model,obs,y,seed,hide_history,width,epochs=7):
    tx=torch.from_numpy(obs).to(DEVICE)
    if hide_history:
        tx=tx.clone()
        tx[:,width:]=0
    labels=torch.from_numpy(y.astype(np.int64)).to(DEVICE)
    gen=torch.Generator(device=DEVICE).manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    model.train()
    for _ in range(epochs):
        order=torch.randperm(len(labels),generator=gen,device=DEVICE)
        for inds in order.split(512):
            loss=torch.nn.functional.cross_entropy(model(tx[inds]),labels[inds])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()

def collect(g, inp, starts, method, model=None):
    """Collect 15-image clipped trajectories with oracle labels, including failed moves."""
    n = len(starts)
    pos = starts.copy()
    live = np.ones(n, bool)
    last = np.full(n, PROBE, int)
    prev = np.full(n, -1, int)
    relative = np.zeros((n, 3), int)
    past_keys = np.full((n, 15), -1, np.int32)
    past_moves = np.full((n, 15), -1, np.int8)
    hist = np.zeros((n, HISTORY, 24), np.float32)
    seen_observations, labels = [], []
    for t in range(15):
        ix = np.flatnonzero(live)
        cur = pos[ix]
        packed = ((relative[ix, 0] + 16)*33 + relative[ix, 1] + 16)*33 + relative[ix, 2] + 16
        req = np.full(len(ix), PROBE, int)
        if t:
            blocked = prev[ix] < 0
            req[blocked] = action(AXES[last[ix[blocked]]], -np.sign(DELTA[last[ix[blocked]]]))
            vi = ix[~blocked]
            row = g.lookup[pos[vi], prev[vi]]
            if (row < 0).any():
                raise RuntimeError("Unknown training pair")
            same = past_keys[vi, :t] == packed[~blocked, None]
            pair = g.X[row]
            base = np.column_stack([(pair[:, :20]-inp.mean)/inp.scale, pair[:, 20:40]/inp.scale,
                                    pair[:, 40:]/2, inp.p[row].reshape(-1, 9)]).astype(np.float32)
            departures = np.stack([(same & (past_moves[vi, :t] == a)).any(1) for a in range(12)], 1)
            obs = np.column_stack((base, hist[vi].reshape(len(vi), 96), departures)).astype(np.float32)
            if len(obs):
                seen_observations.append(obs)
                labels.append(g.teacher[pos[vi]])
                if method == "teacher":
                    req[~blocked] = g.teacher[pos[vi]]
                else:
                    inputs = obs.copy()
                    if method == "no_history":
                        inputs[:, 52:] = 0
                    with torch.inference_mode():
                        req[~blocked] = model(torch.from_numpy(inputs).to(DEVICE)).argmax(1).cpu().numpy()
        stop = req == STOP
        live[ix[stop]] = False
        if t == 14 or stop.all():
            break
        ids = ix[~stop]
        before, request = cur[~stop], req[~stop]
        after = g.nxt[before, request]
        actual = g.coords[after] - g.coords[before]
        step = actual[np.arange(len(ids)), AXES[request]]
        past_keys[ids, t], past_moves[ids, t] = packed[~stop], request
        hist[ids, 1:] = hist[ids, :-1].copy()
        hist[ids, 0] = np.column_stack([(g.F[after]-g.F[before])/inp.scale, actual/2, np.ones(len(ids))])
        relative[ids] += actual
        prev[ids] = -1
        ok = step != 0
        prev[ids[ok]] = action(AXES[request[ok]], step[ok])
        last[ids], pos[ids] = request, after
    return np.concatenate(seen_observations), np.concatenate(labels)


def initialize(seed):
    torch.manual_seed(seed)
    return history_network().to(DEVICE)


def fit_history(grid, inputs, starts, seed):
    # A masked auxiliary learner contributes training trajectories only.
    rng = np.random.default_rng(20261216 + seed)
    subset = starts_for_training(grid, starts, rng)
    obs, labels = collect(grid, inputs, subset, "teacher")
    width = grid.X.shape[1] + 9
    names = ("no_history", "network")
    models = {name: initialize(seed) for name in names}
    sizes = []
    for iteration in range(3):
        sizes.append(len(labels))
        for name, model in models.items():
            fit_network(model, obs, labels, seed + iteration, name == "no_history", width)
        if iteration < 2:
            subset = starts_for_training(grid, starts, rng)
            samples = [collect(grid, inputs, subset, name, model)
                       for name, model in models.items()]
            obs = np.concatenate([obs, *[x for x, _ in samples]])
            labels = np.concatenate([labels, *[y for _, y in samples]])
    model = models["network"].cpu()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite parameters in the history policy")
    return dict(state=model.state_dict(), mean=torch.from_numpy(inputs.mean),
                scale=torch.from_numpy(inputs.scale), width=obs.shape[1], base_width=width), sizes



def transitions(f):
    """Use actual signed changes per step in the same order as streaming inference."""
    side = round(len(f)**(1/3))
    xyz = np.indices((side,)*3).reshape(3, -1).T
    moves = np.array(MOVES)
    before = xyz[:, None, :] - moves[None]
    end, act = np.nonzero(((before >= 0) & (before < side)).all(-1))
    start = np.ravel_multi_index(tuple(before[end, act].T), (side,)*3)
    delta = moves[act]
    x = np.column_stack([f[end], (f[end]-f[start])/delta.sum(1, keepdims=True), delta]).astype("f")
    return x, end, act


def predict(models, x):
    with ThreadPoolExecutor(3) as pool:
        return np.stack(list(pool.map(lambda m: m.predict_proba(x), models)), axis=1)


def fit(g, seed, features):
    regions = g.vol[g.end]
    tasks = defaultdict(list)
    for v in TRAIN:
        tasks[(FOLD_OF[v],)].append(v)
    # Hybrid training excludes both the image source and the beam donor.
    if seed == 0:
        pairs = json.loads((ROOT / "configs/training_pairs.json").read_text())
        for v, src, donor, _ in pairs:
            excluded = tuple(sorted({FOLD_OF[src], FOLD_OF[donor]}))
            tasks[excluded].append(v)
    votes = np.full((len(g.end), 3, 3), np.nan)
    dest = features.parent / "oof"
    dest.mkdir(exist_ok=True, parents=True)
    for excluded, vols in tasks.items():
        train = [v for v in TRAIN if FOLD_OF[v] not in excluded]
        models = fit_heads(train, regions, g.X, g.coords, g.end, seed)
        if len(excluded) == 1:
            rows = np.flatnonzero(~np.isin(regions, train))
            votes[rows] = predict(models, g.X[rows])
        if seed == 0:
            for v in vols:
                source_hash = provenance.check(features / (v + ".npz"))
                with np.load(features / (v + ".npz")) as z:
                    raw = z["raw"]
                x, end, act = transitions(raw)
                table = np.zeros((len(raw), 12, 3, 3), np.float32)
                table[end, act] = predict(models, x)
                path = dest / (v + ".npy")
                np.save(path, table)
                provenance.record(path, {
                    "features": source_hash,
                    "recipe": provenance.recipe("configs/folds_cv5.json", "training/forests.py",
                                                "configs/training_pairs.json"),
                })
        print("Excluded folds", excluded, "seed", seed, flush=True)
    np.testing.assert_allclose(votes.sum(2), 1)
    inputs = SimpleNamespace(p=votes, mean=g.F.mean(0), scale=np.maximum(g.F.std(0), .05))
    weights, sizes = fit_history(g, inputs, np.arange(len(g.vol)), seed)
    EXPORT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXPORT / f"history_{seed}.npz", mean=inputs.mean, scale=inputs.scale,
                        **{k: v.numpy() for k, v in weights["state"].items()})
    final = fit_heads(TRAIN, regions, g.X, g.coords, g.end, seed)
    np.savez_compressed(EXPORT / f"forest_{seed}.npz", **flatten(final))
    print("Training examples by iteration", sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        g = grid(DATA / "features", DATA / "sem_fastgym_v1")
        for seed in range(3) if args.seed is None else [args.seed]:
            fit(g, seed, DATA / "features")


if __name__ == "__main__":
    main()
