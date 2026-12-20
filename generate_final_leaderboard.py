
from pathlib import Path
import pandas as pd

# --------------------------------------------------
# Paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"

CONFIG_AB_FILE = ARTIFACTS / "local_ab" / "leaderboard.csv"
CONFIG_C_FILE = ARTIFACTS / "config_c_results_2" / "leaderboard.csv"

OUTPUT_DIR = ARTIFACTS / "final_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load results
# --------------------------------------------------

ab = pd.read_csv(CONFIG_AB_FILE)
c = pd.read_csv(CONFIG_C_FILE)

print("Config A/B columns:", ab.columns.tolist())
print("Config C columns:", c.columns.tolist())

# --------------------------------------------------
# Standardise column names
# --------------------------------------------------

def standardise_columns(df):
    df = df.copy()

    aliases = {
        # Config A/B metric names
        "val_pr_auc": "pr_auc",
        "val_recall_at_1pct": "recall_at_1pct",
        "val_pr_auc_seen": "pr_auc_seen",
        "val_pr_auc_unseen": "pr_auc_unseen",

        # Alternative naming conventions
        "runtime": "train_seconds",
        "runtime_sec": "train_seconds",
        "runtime_seconds": "train_seconds",
        "training_seconds": "train_seconds",
        "recall_at_top_1pct": "recall_at_1pct",
        "seen_pr_auc": "pr_auc_seen",
        "unseen_pr_auc": "pr_auc_unseen",
    }

    df = df.rename(columns={
        old: new
        for old, new in aliases.items()
        if old in df.columns and new not in df.columns
    })

    required = [
        "config",
        "dataset",
        "seed",
        "pr_auc",
        "recall_at_1pct",
        "pr_auc_seen",
        "pr_auc_unseen",
        "train_seconds",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    return df[required]

ab = standardise_columns(ab)
c = standardise_columns(c)

# --------------------------------------------------
# Merge Config A, B and C
# --------------------------------------------------

results = pd.concat([ab, c], ignore_index=True)

# Standardise dataset names
dataset_mapping = {
    "wikipedia": "D1",
    "reddit": "D2",
    "mooc": "D3",
    "d4": "D4",
    "D1": "D1",
    "D2": "D2",
    "D3": "D3",
    "D4": "D4",
}

results["dataset_id"] = results["dataset"].map(dataset_mapping)

if results["dataset_id"].isna().any():
    unknown = results.loc[
        results["dataset_id"].isna(), "dataset"
    ].unique()
    raise ValueError(f"Unknown dataset names: {unknown}")

results["dataset"] = results["dataset_id"]

# Sort rows
results = results.sort_values(
    ["dataset", "config", "seed"]
).reset_index(drop=True)

# --------------------------------------------------
# Validate the 24 expected runs
# --------------------------------------------------

expected = {
    (dataset, config, seed)
    for dataset in ["D1", "D2", "D3", "D4"]
    for config in ["A", "B", "C"]
    for seed in [42, 123]
}

actual = set(
    zip(results["dataset"], results["config"], results["seed"])
)

if len(results) != 24:
    raise ValueError(
        f"Expected 24 runs, found {len(results)}."
    )

if actual != expected:
    print("Missing runs:", expected - actual)
    print("Unexpected runs:", actual - expected)
    raise ValueError("The run combinations do not match expectations.")

if results.duplicated(["dataset", "config", "seed"]).any():
    raise ValueError("Duplicate dataset/config/seed combinations found.")

# --------------------------------------------------
# Save detailed 24-run leaderboard
# --------------------------------------------------

detailed_file = OUTPUT_DIR / "leaderboard_24_runs.csv"
results.to_csv(detailed_file, index=False)

# --------------------------------------------------
# Calculate mean and standard deviation across seeds
# --------------------------------------------------

metrics = [
    "pr_auc",
    "recall_at_1pct",
    "pr_auc_seen",
    "pr_auc_unseen",
    "train_seconds",
]

summary = (
    results
    .groupby(["dataset", "config"])[metrics]
    .agg(["mean", "std"])
    .reset_index()
)

# Flatten multi-level column names
summary.columns = [
    "_".join(str(x) for x in col if x).rstrip("_")
    if isinstance(col, tuple)
    else col
    for col in summary.columns
]

summary_file = OUTPUT_DIR / "leaderboard_summary.csv"
summary.to_csv(summary_file, index=False)

# --------------------------------------------------
# Check whether Config B beats Config A
# --------------------------------------------------

comparison = (
    summary.pivot(
        index="dataset",
        columns="config",
        values="pr_auc_mean",
    )
)

comparison["B_beats_A"] = comparison["B"] > comparison["A"]

print("\n===== CONFIG B vs CONFIG A =====")
print(comparison)

# --------------------------------------------------
# Final output
# --------------------------------------------------

print("\n===== FINAL LEADERBOARD GENERATED =====")
print("Total runs:", len(results))
print("Detailed leaderboard:", detailed_file)
print("Summary leaderboard:", summary_file)

print("\n===== DETAILED RESULTS =====")
print(results.to_string(index=False))

print("\n===== SUMMARY =====")
print(summary.to_string(index=False))
