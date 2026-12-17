"""Paired CPU timing on forty external starts. Run in a fresh process."""
import argparse
import os
import platform
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def setup(args):
    import psutil
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_MAX_ACTIVE_LEVELS="1",
                      OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    if args.avx2:
        os.environ.update(OPENBLAS_CORETYPE="Haswell", ATEN_CPU_CAPABILITY="avx2",
                          NPY_DISABLE_CPU_FEATURES="AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL",
                          MKL_ENABLE_INSTRUCTIONS="AVX2", ONEDNN_MAX_CPU_ISA="AVX2", DNNL_MAX_CPU_ISA="AVX2")
    for lib in ("OMP", "MKL", "NUMEXPR", "OPENBLAS"):
        os.environ[lib + "_NUM_THREADS"] = str(args.threads)
    if args.cores:
        if len(set(args.cores)) != args.threads:
            raise ValueError("Choose one logical CPU per physical core, matching --threads")
        psutil.Process().cpu_affinity(args.cores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path, default=ROOT / "data/external")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--cores", type=int, nargs="+")
    parser.add_argument("--avx2", action="store_true", help="Use the original x86-64 AVX2 caps")
    parser.add_argument("--check-only", action="store_true", help="One pass against frozen CPU actions")
    args = parser.parse_args()
    setup(args)
    import cv2
    import torch
    import numpy as np
    import pandas as pd
    import psutil
    from threadpoolctl import threadpool_limits
    from afas.online import controller, open_grid, episode
    from afas.catalog import MODELS
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(args.threads)
    cv2.ocl.setUseOpenCL(False)
    from verify import verified
    verified()
    ref = pd.read_csv(ROOT / "results/cpu.csv")
    sample = ref[(ref.rep == 1) & (ref.model == "M00")].sort_values("volume")
    expected = ref[ref.rep == 1].set_index(["model", "volume"], verify_integrity=True)
    if len(sample) != 40 or len(expected) != 160:
        raise ValueError("Incomplete CPU reference")
    rng = np.random.default_rng(34013)
    rows = []
    with threadpool_limits(limits=args.threads):
        policies = {m: controller(m) for m in MODELS}
        warmup = open_grid(args.grids / "ext_01.npy")
        for m in rng.permutation(list(MODELS)):
            episode(policies[m], warmup, (0, 0, 0))
        for rep in range(1, 2 if args.check_only else 4):
            for block, idx in enumerate(rng.permutation(len(sample))):
                row = sample.iloc[idx]
                vol = row.volume
                pos = tuple(int(row[c]) for c in ("start_z", "start_x", "start_y"))
                grid = open_grid(args.grids / (vol + ".npy"))
                for order, m in enumerate(rng.permutation(list(MODELS))):
                    rec = episode(policies[m], grid, pos)
                    target = expected.loc[(m, vol)]
                    comparisons = {k + "_match": rec[k] == target[k] for k in ("outcome", "images", "actions")}
                    rows.append(dict(rep=rep, block=block, order=order, model=m, volume=vol,
                                     start_z=pos[0], start_x=pos[1], start_y=pos[2], budget=15,
                                     **rec, **comparisons))
            print(f"Finished pass {rep}", flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA initialized during CPU benchmark")
    results = pd.DataFrame(rows)
    print(results.groupby("model").ms.quantile([.25, .5, .75]).unstack())
    flags = results[["outcome_match", "images_match", "actions_match"]]
    print("Reference matches", flags.sum().to_dict(), "of", len(results))
    if not flags.all().all():
        print(results.loc[~flags.all(axis=1), ["volume", "model", "actions"]].to_string(index=False))
        raise SystemExit("CPU replay differences detected. Check library versions and thread settings.")
    if args.check_only:
        return
    args.output.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output / "episodes.csv", index=False)
    proc = psutil.Process()
    meta = dict(cpu=platform.processor(), platform=platform.platform(), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__, threads=args.threads,
                affinity=proc.cpu_affinity() if hasattr(proc, "cpu_affinity") else None, avx2=args.avx2,
                order_seed=34013, repetitions=3, budget=15)
    (args.output / "environment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
