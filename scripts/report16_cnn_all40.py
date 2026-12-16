"""Fit the separate all-40 models after primary cross-validation has finished."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runner = runpy.run_path(str(Path(__file__).with_name("report16_cnn.py")))
    manifest = json.loads((args.primary / "run.json").read_text())
    digest = hashlib.sha256(args.table.read_bytes()).hexdigest()
    if digest != manifest["table_sha256"]:
        raise ValueError("Primary and all-40 inputs differ")
    cache = runner["RecordedViews"](args.table, manifest["folds"])
    groups = list(range(5))
    for seed in manifest["seeds"]:
        for arm in manifest["arms"]:
            dest = args.output / f"seed{seed}" / arm
            if (dest / "metrics.json").exists():
                continue
            durations, target_rows = [], []
            for fold in groups:
                root = args.primary / f"seed{seed}" / arm / f"fold{fold}"
                info = json.loads((root / "metrics.json").read_text())
                pred = pd.read_csv(root / "predictions.csv.gz", float_precision="round_trip")
                if set(info["config"]["splits"]["test"]) != set(pred.volume):
                    raise ValueError("Wrong calibration population")
                target_rows.append(pred.loc[pred[list(runner["AXES"])].eq(0).all(axis=1)])
                durations.append(info["config"]["epochs"])
            targets = pd.concat(target_rows, ignore_index=True)
            targets["stop_score"] = targets.stop_score.astype("float32")
            if set(targets.volume) != set(cache.volumes(groups)):
                raise ValueError("Expected out-of-fold target scores from all 40 regions")
            # Freeze a single duration via the median inner-selected epoch across folds.
            epochs = int(np.median(durations))
            threshold = runner["helpers"]["stop_threshold"](targets, runner["RECALL"])
            history = []
            model = runner["fit"](cache, arm, seed, groups, epochs,
                                  lambda m, e, loss: history.append({"epoch": e, "loss": loss}))
            dest.mkdir(parents=True, exist_ok=True)
            config = dict(info["config"])
            config.update(fold=None, epochs=epochs, duration_selection_validation=None,
                          splits={"train": cache.volumes(groups), "test": []},
                          calibration="Out-of-fold primary predictions of all 40 regions",
                          selected_durations=durations, comparison="B_in_sample")
            runner["save_checkpoint"](dest / "model.pt", {"config": config, "state": model.state_dict(),
                                                         "epoch": epochs, "stop_threshold": threshold})
            all_pred = pd.concat([cache.predict(model, arm, g) for g in groups], ignore_index=True)
            regions, macro = runner["helpers"]["summarize"](all_pred, threshold)
            regions.to_csv(dest / "in_sample_per_region.csv", index=False)
            runner["save_json"](dest / "metrics.json", {"config": config, "threshold": threshold,
                                                        "in_sample_macro": macro, "history": history})
            print(f"Finished all-40 {arm} seed {seed}, {epochs} epochs", flush=True)


if __name__ == "__main__":
    main()
