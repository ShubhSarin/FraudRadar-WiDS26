
import json
import sys
from pathlib import Path

import numpy as np

# Make week-1/stubs importable.
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "week-1"))

from stubs.splits_and_metrics import (
    TemporalStream,
    strict_chronological_split,
    verify_test_manifest,
)

RAW_DIR = ROOT
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = ["wikipedia", "reddit", "mooc"]


def save_stream(stream, path):
    np.savez_compressed(
        path,
        src=stream.src,
        dst=stream.dst,
        t=stream.t,
        msg=stream.msg,
        y=stream.y,
    )


for name in DATASETS:
    print(f"\nProcessing {name.upper()}...")

    # Load original dataset.
    with np.load(RAW_DIR / f"{name}.npz") as data:
        stream = TemporalStream(
            src=data["src"].copy(),
            dst=data["dst"].copy(),
            t=data["t"].copy(),
            msg=data["msg"].copy(),
            y=data["y"].copy(),
        )

    # Generate canonical chronological splits.
    train, val, test, manifest = strict_chronological_split(stream)

    # Verify chronological separation.
    assert train.t.max() < val.t.min()
    assert val.t.max() < test.t.min()

    # Verify the test manifest and its exact SHA-256 contract.
    verify_test_manifest(test, manifest)

    # Save all three partitions.
    save_stream(train, PROCESSED_DIR / f"{name}_train.npz")
    save_stream(val, PROCESSED_DIR / f"{name}_val.npz")
    save_stream(test, PROCESSED_DIR / f"{name}_test.npz")

    # Convert the set and NumPy scalar values for JSON serialization.
    json_manifest = {
        "num_events": int(manifest["num_events"]),
        "val_start_idx": int(manifest["val_start_idx"]),
        "test_start_idx": int(manifest["test_start_idx"]),
        "t_train_max": int(manifest["t_train_max"]),
        "t_val_min": int(manifest["t_val_min"]),
        "t_val_max": int(manifest["t_val_max"]),
        "t_test_min": int(manifest["t_test_min"]),
        "test_sha256": manifest["test_sha256"],
        "seen_train_nodes": sorted(
            int(node) for node in manifest["seen_train_nodes"]
        ),
    }

    with open(MANIFEST_DIR / f"{name}_manifest.json", "w") as f:
        json.dump(json_manifest, f, indent=2)

    print(f"Events: {stream.num_events:,}")
    print(f"Train:  {train.num_events:,}")
    print(f"Val:    {val.num_events:,}")
    print(f"Test:   {test.num_events:,}")
    print(f"Train max timestamp: {train.t.max()}")
    print(f"Val min timestamp:   {val.t.min()}")
    print(f"Val max timestamp:   {val.t.max()}")
    print(f"Test min timestamp:  {test.t.min()}")
    print(f"Test SHA-256: {manifest['test_sha256']}")
    print("Manifest verified.")

print("\nAll D1-D3 splits generated successfully.")
