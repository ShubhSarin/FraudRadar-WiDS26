
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "week-1"))

from stubs.synth_fraud_ring import generate_synthetic_fraud_ctdg
from stubs.splits_and_metrics import (
    strict_chronological_split,
    verify_test_manifest,
)

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"

for directory in [RAW_DIR, PROCESSED_DIR, MANIFEST_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Generate D4 with the intended fixed configuration
# --------------------------------------------------

SEED = 42

stream, metadata = generate_synthetic_fraud_ctdg(
    num_accounts=5_000,
    num_edges=150_000,
    fraud_rate=0.01,
    horizon_seconds=30 * 86_400,
    edge_dim=16,
    seed=SEED,
)

print("D4 generated successfully.")
print(f"Events:       {stream.num_events:,}")
print(f"Nodes:        {stream.num_nodes:,}")
print(f"Features:     {stream.msg.shape[1]}")
print(f"Fraud events: {int(stream.y.sum()):,}")
print(f"Fraud rate:   {stream.y.mean():.4%}")
print(f"Timestamp:    {stream.t.min()} - {stream.t.max()}")


# --------------------------------------------------
# 2. Save the original generated stream
# --------------------------------------------------

np.savez_compressed(
    RAW_DIR / "d4.npz",
    src=stream.src,
    dst=stream.dst,
    t=stream.t,
    msg=stream.msg,
    y=stream.y,
)

# Preserve ring IDs separately for future analysis.
np.save(
    RAW_DIR / "d4_ring_ids.npy",
    metadata["ring_ids"],
)

generator_metadata = {
    "seed": SEED,
    "num_accounts": 5_000,
    "num_edges": 150_000,
    "fraud_rate": 0.01,
    "horizon_seconds": 30 * 86_400,
    "edge_dim": 16,
    "shift_timestamp": int(metadata["shift_timestamp"]),
    "num_fraud_rings": int(
        len(np.unique(metadata["ring_ids"][metadata["ring_ids"] >= 0]))
    ),
}

with open(RAW_DIR / "d4_metadata.json", "w") as f:
    json.dump(generator_metadata, f, indent=2)


# --------------------------------------------------
# 3. Generate chronological splits
# --------------------------------------------------

train, val, test, manifest = strict_chronological_split(stream)

assert train.num_events + val.num_events + test.num_events == stream.num_events

assert train.t.max() < val.t.min()
assert val.t.max() < test.t.min()

# Verify test SHA-256 using exactly src, dst, t and y.
verify_test_manifest(test, manifest)


# --------------------------------------------------
# 4. Save train, validation and test partitions
# --------------------------------------------------

def save_stream(split, path):
    np.savez_compressed(
        path,
        src=split.src,
        dst=split.dst,
        t=split.t,
        msg=split.msg,
        y=split.y,
    )


save_stream(train, PROCESSED_DIR / "d4_train.npz")
save_stream(val, PROCESSED_DIR / "d4_val.npz")
save_stream(test, PROCESSED_DIR / "d4_test.npz")


# --------------------------------------------------
# 5. Save the test manifest
# --------------------------------------------------

json_manifest = {
    "dataset": "d4",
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

with open(MANIFEST_DIR / "d4_manifest.json", "w") as f:
    json.dump(json_manifest, f, indent=2)


# --------------------------------------------------
# 6. Print final report
# --------------------------------------------------

print("\nD4 CHRONOLOGICAL SPLITS")
print(f"Train events: {train.num_events:,}")
print(f"Val events:   {val.num_events:,}")
print(f"Test events:  {test.num_events:,}")

print(f"\nTrain max timestamp: {train.t.max()}")
print(f"Val min timestamp:   {val.t.min()}")
print(f"Val max timestamp:   {val.t.max()}")
print(f"Test min timestamp:  {test.t.min()}")

print(f"\nTest SHA-256: {manifest['test_sha256']}")
print("Manifest verified.")

print("\nD4 generation and splitting completed successfully.")
