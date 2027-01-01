import json
import numpy as np
from pathlib import Path
from torch_geometric.datasets import JODIEDataset

from stubs.splits_and_metrics import (
    TemporalStream,
    strict_chronological_split
)

# Load D1 Wikipedia
dataset = JODIEDataset(
    root="week-1/data_cache",
    name="wikipedia"
)

data = dataset[0]

# Convert PyTorch tensors to NumPy
stream = TemporalStream(
    src=data.src.cpu().numpy(),
    dst=data.dst.cpu().numpy(),
    t=data.t.cpu().numpy(),
    msg=data.msg.cpu().numpy(),
    y=data.y.cpu().numpy()
)

# Generate chronological splits
train, val, test, manifest = strict_chronological_split(stream)

# Do not evaluate or train on test.
# Save only its integrity hash and split metadata.

manifest["dataset"] = "D1_Wikipedia"
manifest["train_events"] = train.num_events
manifest["validation_events"] = val.num_events
manifest["test_events"] = test.num_events

# Remove node list from JSON and save separately as a count
manifest["seen_train_node_count"] = len(manifest["seen_train_nodes"])
manifest.pop("seen_train_nodes")

# Save manifest
output_dir = Path("week-1/manifests")
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "D1_wikipedia.json", "w") as f:
    json.dump(manifest, f, indent=4)

print("D1 manifest generated successfully!")
print("Train events:", train.num_events)
print("Validation events:", val.num_events)
print("Test events (locked):", test.num_events)
print("Train maximum timestamp:", manifest["t_train_max"])
print("Validation minimum timestamp:", manifest["t_val_min"])
print("Validation maximum timestamp:", manifest["t_val_max"])
print("Test minimum timestamp:", manifest["t_test_min"])
print("Test SHA-256:", manifest["test_sha256"])