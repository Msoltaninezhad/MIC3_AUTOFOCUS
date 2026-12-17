"""Replay a single closed-loop episode from raw SEM images."""
import argparse
import json
import re
from pathlib import Path
import cv2
import torch
from afas.catalog import MODELS
from afas.online import controller, episode, open_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--start", type=int, nargs=3, metavar=("Z", "X", "Y"), required=True)
    parser.add_argument("--budget", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if not args.grid.is_file():
        hint = "See DATA.md for grid preparation."
        match = re.fullmatch(r"(ext|vol)_(\d{2})\.npy", args.grid.name)
        if match and 1 <= int(match[2]) <= 40:
            split = "external" if match[1] == "ext" else "familiar"
            hint = f"See DATA.md, then run python prepare.py build --split {split} --volume {int(match[2])}."
        parser.error(f"Grid missing at {args.grid}. {hint}")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    policy = controller(args.model, args.seed)
    result = episode(policy, open_grid(args.grid), args.start, args.budget)
    print(json.dumps({"model": MODELS[args.model], **result}))


if __name__ == "__main__":
    main()
