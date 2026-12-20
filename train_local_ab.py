from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
WEEK1 = ROOT / "week-1"

# baselines.py imports modules using: from stubs...
sys.path.insert(0, str(WEEK1))

from stubs.baselines import (
    run_config_a_feature_only_lgbm,
    run_config_b_causal_rolling_lgbm_optuna,
)
from stubs.splits_and_metrics import TemporalStream


DATASETS = {
    "wikipedia": "D1",
    "reddit": "D2",
    "mooc": "D3",
    "d4": "D4",
}

SEEDS = [42, 123]
OUTPUT_DIR = ROOT / "artifacts" / "local_ab"


def load_stream(dataset: str, split: str) -> TemporalStream:
    """Load one saved split. This runner never loads test data."""
    path = ROOT / "data" / "processed" / f"{dataset}_{split}.npz"

    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")

    with np.load(path, allow_pickle=False) as data:
        required = {"src", "dst", "t", "msg", "y"}
        missing = required - set(data.files)

        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")

        stream = TemporalStream(
            src=data["src"],
            dst=data["dst"],
            t=data["t"],
            msg=data["msg"],
            y=data["y"],
        )

    return stream


def validate_streams(
    train: TemporalStream,
    val: TemporalStream,
    dataset: str,
) -> None:
    """Basic integrity and chronological checks."""
    for name, stream in [("train", train), ("val", val)]:
        n = len(stream.y)

        if not all(
            len(array) == n
            for array in (stream.src, stream.dst, stream.t, stream.msg)
        ):
            raise ValueError(f"{dataset}: inconsistent array lengths in {name}")

        if n == 0:
            raise ValueError(f"{dataset}: {name} split is empty")

        if not np.all(np.isfinite(stream.msg)):
            raise ValueError(f"{dataset}: non-finite features in {name}")

        if not np.all(np.isin(stream.y, [0, 1])):
            raise ValueError(f"{dataset}: labels must be binary")

        if np.any(np.diff(stream.t) < 0):
            raise ValueError(f"{dataset}: {name} timestamps are not sorted")

    if train.t.max() >= val.t.min():
        raise ValueError(
            f"{dataset}: train/validation timestamp boundary is not strict"
        )

    if train.msg.shape[1] != val.msg.shape[1]:
        raise ValueError(f"{dataset}: train/validation feature dimensions differ")


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot JSON-serialize {type(value)}")


def save_run(
    dataset: str,
    config: str,
    seed: int,
    result: dict,
) -> dict:
    """Save predictions, model, and run metadata."""
    run_dir = OUTPUT_DIR / dataset
    run_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{config}_{dataset}_seed{seed}"

    # Save validation predictions for later analysis.
    np.savez_compressed(
        run_dir / f"{run_name}_predictions.npz",
        val_probs=np.asarray(result["val_probs"], dtype=np.float32),
    )

    # Save the fitted LightGBM model.
    model = result.get("model")
    if model is not None:
        model.booster_.save_model(str(run_dir / f"{run_name}.txt"))

    record = {
        "dataset": dataset,
        "dataset_id": DATASETS[dataset],
        "config": config,
        "seed": seed,
        "val_metrics": result["val_metrics"],
        "train_seconds": result["train_seconds"],
    }

    if config == "B":
        record["best_params"] = result["best_params"]
        record["optuna_best_value"] = result["optuna_best_value"]
        record["feature_importances"] = result["feature_importances"]

    with open(run_dir / f"{run_name}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=json_default)

    return record


def run(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    selected_datasets = args.datasets or list(DATASETS.keys())

    for dataset in selected_datasets:
        print("\n" + "=" * 72)
        print(f"{DATASETS[dataset]} — {dataset.upper()}")
        print("=" * 72)

        train = load_stream(dataset, "train")
        val = load_stream(dataset, "val")

        validate_streams(train, val, dataset)

        print(
            f"Train: {len(train.y):,} events | "
            f"positives: {int(train.y.sum()):,}"
        )
        print(
            f"Val:   {len(val.y):,} events | "
            f"positives: {int(val.y.sum()):,}"
        )
        print(f"Raw feature dimensions: {train.msg.shape[1]}")

        for seed in SEEDS:
            print(f"\n--- Config A | seed={seed} ---")
            start = time.perf_counter()

            result_a = run_config_a_feature_only_lgbm(
                train=train,
                val=val,
                seed=seed,
            )

            record_a = save_run(dataset, "A", seed, result_a)
            records.append(record_a)

            print("Validation metrics:", result_a["val_metrics"])
            print(f"Runtime: {time.perf_counter() - start:.1f}s")

            print(
                f"\n--- Config B | seed={seed} | "
                f"Optuna trials={args.trials} ---"
            )
            start = time.perf_counter()

            result_b = run_config_b_causal_rolling_lgbm_optuna(
                train=train,
                val=val,
                n_trials=args.trials,
                seed=seed,
            )

            record_b = save_run(dataset, "B", seed, result_b)
            records.append(record_b)

            print("Validation metrics:", result_b["val_metrics"])
            print("Best Optuna PR-AUC:", result_b["optuna_best_value"])
            print("Best parameters:", result_b["best_params"])
            print(f"Runtime: {time.perf_counter() - start:.1f}s")

    # Save all results as JSON.
    with open(OUTPUT_DIR / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, default=json_default)

    # Flatten metrics into a CSV leaderboard.
    csv_rows = []

    for record in records:
        row = {
            "dataset": record["dataset"],
            "dataset_id": record["dataset_id"],
            "config": record["config"],
            "seed": record["seed"],
            "train_seconds": record["train_seconds"],
        }

        for metric, value in record["val_metrics"].items():
            row[f"val_{metric}"] = value

        if "optuna_best_value" in record:
            row["optuna_best_value"] = record["optuna_best_value"]

        csv_rows.append(row)

    fieldnames = sorted({key for row in csv_rows for key in row})

    with open(
        OUTPUT_DIR / "leaderboard.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n" + "=" * 72)
    print("LOCAL CONFIG A/B TRAINING COMPLETED")
    print("=" * 72)
    print(f"Runs completed: {len(records)}")
    print(f"Results directory: {OUTPUT_DIR}")
    print("Leaderboard: artifacts/local_ab/leaderboard.csv")
    print("Full results: artifacts/local_ab/all_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=None,
        help="Datasets to run. Default: all four.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=50,
        help="Number of Optuna trials per Config B run.",
    )

    arguments = parser.parse_args()
    run(arguments)