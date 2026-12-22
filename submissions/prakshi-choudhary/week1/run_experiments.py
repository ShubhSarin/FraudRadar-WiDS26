
from pathlib import Path
import argparse
import json
import gc

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import average_precision_score
from torch_geometric.datasets import JODIEDataset

from stubs.splits_and_metrics import (
    TemporalStream,
    strict_chronological_split,
    verify_test_manifest,
)

from stubs.synth_fraud_ring import (
    generate_synthetic_fraud_ctdg,
)

from stubs.causal_features import (
    extract_causal_rolling_features,
)

from stubs.leakage_guard import (
    LeakageGuard,
    LeakageGuardError,
    inject_trap_random_split,
    inject_trap_pre_update_features,
    inject_trap_full_timeline_stats,
)

from stubs.baselines import (
    run_config_a_feature_only_lgbm,
    run_config_b_causal_rolling_lgbm_optuna,
    run_config_c_static_graphsage,
)


WEEK = Path(__file__).resolve().parent
ROOT = WEEK.parents[2]

RESULTS = WEEK / "results"
MANIFESTS = WEEK / "manifests"
CACHE = ROOT / "data_cache"

for folder in (RESULTS, MANIFESTS, CACHE):
    folder.mkdir(parents=True, exist_ok=True)


DATASETS = {
    "D1": "wikipedia",
    "D2": "reddit",
    "D3": "mooc",
    "D4": "synthetic",
}

SEEDS = [42, 123]



# UTILITIES
def save_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        )
    )

    temporary.replace(path)


def clean_number(value):

    value = float(value)

    return value if np.isfinite(value) else None


def concatenate_streams(a, b):

    return TemporalStream(
        src=np.concatenate([a.src, b.src]),
        dst=np.concatenate([a.dst, b.dst]),
        t=np.concatenate([a.t, b.t]),
        msg=np.concatenate([a.msg, b.msg]),
        y=np.concatenate([a.y, b.y]),
    )


# ==================================================
# DATASET LOADING AND LOCKED MANIFESTS
# ==================================================

def load_dataset(dataset_id):

    print(
        f"\nLoading {dataset_id}: "
        f"{DATASETS[dataset_id]}",
        flush=True,
    )

    if dataset_id == "D4":

        stream, metadata = (
            generate_synthetic_fraud_ctdg(
                num_accounts=5000,
                num_edges=150000,
                fraud_rate=0.01,
                seed=42,
            )
        )

        return stream

    dataset = JODIEDataset(
        root=str(CACHE),
        name=DATASETS[dataset_id],
    )

    data = dataset[0]

    return TemporalStream(
        src=data.src.cpu().numpy().astype(np.int64),
        dst=data.dst.cpu().numpy().astype(np.int64),
        t=data.t.cpu().numpy().astype(np.int64),
        msg=data.msg.cpu().numpy().astype(np.float32),
        y=data.y.cpu().numpy().astype(np.int64).reshape(-1),
    )


def prepare_dataset(dataset_id):

    stream = load_dataset(dataset_id)

    train, val, test, manifest = (
        strict_chronological_split(stream)
    )

    LeakageGuard.check_split_monotonicity(
        train, val, test
    )

    manifest["dataset"] = dataset_id
    manifest["name"] = DATASETS[dataset_id]

    path = MANIFESTS / f"{dataset_id}_split.json"

    # Never overwrite an existing locked manifest.
    if path.exists():

        locked_manifest = json.loads(
            path.read_text()
        )

        if locked_manifest != manifest:
            raise RuntimeError(
                f"{dataset_id}: locked manifest changed!"
            )

        verify_test_manifest(
            test, locked_manifest
        )

        print("Existing manifest verified.")

    else:

        verify_test_manifest(test, manifest)
        save_json(path, manifest)

        print("New manifest locked.")

    print("Total events:", stream.num_events)
    print("Train:", train.num_events)
    print("Validation:", val.num_events)
    print("Locked test:", test.num_events)

    print(
        "Train positive rate:",
        round(float(train.y.mean()) * 100, 4),
        "%",
    )

    print(
        "Validation positive rate:",
        round(float(val.y.mean()) * 100, 4),
        "%",
    )

    print("SHA-256:", manifest["test_sha256"])

    # No test data is returned to model-training code.
    del test, stream

    return train, val, manifest


# ==================================================
# FIXED MODEL FOR LEAKAGE EXPERIMENTS
# ==================================================

def fit_diagnostic_model(X, y, seed=42):

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=10.0,
        random_state=seed,
        n_jobs=2,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )

    model.fit(X, y)

    return model


def causal_matrix(stream):

    rolling, names = extract_causal_rolling_features(
        stream.src,
        stream.dst,
        stream.t,
    )

    return np.column_stack(
        [stream.msg, rolling]
    )


def score_model(model, X, y):

    probs = model.predict_proba(X)[:, 1]

    return float(
        average_precision_score(y, probs)
    )


def expect_guard_error(name, check):

    try:
        check()

    except LeakageGuardError as exc:

        print(
            f"GUARD CAUGHT {name}: {exc}",
            flush=True,
        )

        return str(exc)

    raise RuntimeError(
        f"LeakageGuard failed to catch {name}"
    )


# ==================================================
# D1 LEAKAGE EXPERIMENTS
# ==================================================

def run_leakage_experiments():

    train, val, manifest = prepare_dataset("D1")

    # Use only the unlocked development pool.
    pool = concatenate_streams(train, val)

    # Separate diagnostic split inside development data.
    clean_train, clean_val, diagnostic_holdout, _ = (
        strict_chronological_split(pool)
    )

    del diagnostic_holdout

    nt = clean_train.num_events
    nv = clean_val.num_events

    if not np.any(clean_val.y == 1):
        raise RuntimeError(
            "Diagnostic validation has no positives."
        )

    X = causal_matrix(pool)

    X_train = X[:nt]
    X_val = X[nt:nt + nv]

    clean_model = fit_diagnostic_model(
        X_train, clean_train.y
    )

    clean_ap = score_model(
        clean_model, X_val, clean_val.y
    )

    print("\nCLEAN CAUSAL AP:", clean_ap)

    scores = {
        "Clean causal": clean_ap,
    }

    guard_results = {}

    # ------------------------------------------------
    # Trap 1: Random event splitting
    # ------------------------------------------------

    random_train, random_val, random_holdout = (
        inject_trap_random_split(
            pool,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )
    )

    guard_results["random_split"] = expect_guard_error(
        "Random split",
        lambda: LeakageGuard.check_split_monotonicity(
            random_train,
            random_val,
            random_holdout,
        ),
    )

    # Reconstruct the same random membership for
    # selecting rolling features computed on the stream.
    rng = np.random.default_rng(42)
    indices = rng.permutation(pool.num_events)

    a = int(pool.num_events * (1 - 0.15 - 0.15))
    b = int(pool.num_events * (1 - 0.15))

    train_idx = indices[:a]
    val_idx = indices[a:b]

    train_idx = train_idx[
        np.argsort(pool.t[train_idx], kind="stable")
    ]

    val_idx = val_idx[
        np.argsort(pool.t[val_idx], kind="stable")
    ]

    assert np.array_equal(
        pool.src[train_idx], random_train.src
    )

    assert np.array_equal(
        pool.dst[val_idx], random_val.dst
    )

    random_model = fit_diagnostic_model(
        X[train_idx],
        random_train.y,
    )

    scores["Random split"] = score_model(
        random_model,
        X[val_idx],
        random_val.y,
    )

    print(
        "RANDOM SPLIT AP:",
        scores["Random split"],
    )

    # ------------------------------------------------
    # Trap 2: Pre-predict state update
    # ------------------------------------------------

    pre_features = inject_trap_pre_update_features(
        pool.src,
        pool.dst,
        pool.t,
        pool.y,
    )

    X_pre = np.column_stack([X, pre_features])

    pre_model = fit_diagnostic_model(
        X_pre[:nt],
        clean_train.y,
    )

    scores["Pre-predict update"] = score_model(
        pre_model,
        X_pre[nt:nt + nv],
        clean_val.y,
    )

    # The planted trap includes the current event
    # in its own state/history.
    num_nodes = int(
        max(pool.src.max(), pool.dst.max())
    ) + 1

    update_times = np.full(
        num_nodes, -1, dtype=np.int64
    )

    update_times[
        [pool.src[0], pool.dst[0]]
    ] = pool.t[0]

    guard_results["pre_update"] = expect_guard_error(
        "Pre-predict update",
        lambda: LeakageGuard.check_pre_forward_timestamps(
            batch_src=pool.src[:1],
            batch_dst=pool.dst[:1],
            batch_t=pool.t[:1],
            node_last_update_t=update_times,
            sampled_neighbor_eids=np.array([0]),
            sampled_neighbor_t=pool.t[:1],
            batch_start_eid=0,
        ),
    )

    print(
        "PRE-UPDATE AP:",
        scores["Pre-predict update"],
    )

    del X_pre, pre_features, pre_model

    # ------------------------------------------------
    # Trap 3: Full-timeline graph statistics
    # ------------------------------------------------

    full_features = (
        inject_trap_full_timeline_stats(pool)
    )

    X_full = np.column_stack([X, full_features])

    full_model = fit_diagnostic_model(
        X_full[:nt],
        clean_train.y,
    )

    scores["Full-timeline stats"] = score_model(
        full_model,
        X_full[nt:nt + nv],
        clean_val.y,
    )

    cutoff = int(
        clean_val.t[clean_val.num_events // 2]
    )

    guard_results["full_timeline"] = expect_guard_error(
        "Full-timeline statistics",
        lambda: LeakageGuard.check_future_perturbation_invariance(
            inject_trap_full_timeline_stats,
            pool,
            cutoff,
        ),
    )

    print(
        "FULL-TIMELINE AP:",
        scores["Full-timeline stats"],
    )

    del X_full, full_features, full_model

    # ------------------------------------------------
    # Clean Future-Perturbation Invariance
    # ------------------------------------------------

    def clean_predictor(stream):

        return clean_model.predict_proba(
            causal_matrix(stream)
        )[:, 1]

    LeakageGuard.check_future_perturbation_invariance(
        clean_predictor,
        pool,
        cutoff,
    )

    guard_results["future_perturbation"] = "PASS"

    print("Future-Perturbation Invariance: PASS")

    # ------------------------------------------------
    # Clean Shuffled-Label Collapse
    # ------------------------------------------------

    def shuffled_callback(a, b, seed):

        combined = concatenate_streams(a, b)
        features = causal_matrix(combined)

        count = a.num_events

        model = fit_diagnostic_model(
            features[:count], a.y, seed
        )

        return score_model(
            model,
            features[count:],
            b.y,
        )

    shuffled_ap = None

    try:

        shuffled_ap = (
            LeakageGuard.check_shuffled_label_collapse(
                shuffled_callback,
                clean_train,
                clean_val,
                seed=42,
            )
        )

        guard_results["shuffled_label_collapse"] = "PASS"

        print(
            "Shuffled-Label Collapse: PASS",
            shuffled_ap,
        )

    except LeakageGuardError as exc:

        guard_results["shuffled_label_collapse"] = (
            f"FAIL: {exc}"
        )

        print("Shuffled-Label Collapse:", exc)

    # ------------------------------------------------
    # Save results
    # ------------------------------------------------

    rows = []

    for name, ap in scores.items():

        rows.append({
            "experiment": name,
            "pr_auc": ap,
            "inflation": ap - clean_ap,
        })

    table = pd.DataFrame(rows)

    table.to_csv(
        RESULTS / "D1_leakage_results.csv",
        index=False,
    )

    save_json(
        RESULTS / "D1_leakage_checks.json",
        {
            "guard_results": guard_results,
            "shuffled_label_ap": shuffled_ap,
            "validation_positive_rate": float(
                clean_val.y.mean()
            ),
            "diagnostic_protocol": (
                "70/15/15 splits within unlocked D1 "
                "development pool; official test excluded"
            ),
        },
    )

    # Create the required leakage inflation chart.
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5)
    )

    colors = [
        "#16a34a",
        "#dc2626",
        "#dc2626",
        "#dc2626",
    ]

    axes[0].bar(
        table["experiment"],
        table["pr_auc"],
        color=colors,
    )

    axes[0].set_title("D1: Validation Average Precision")
    axes[0].set_ylabel("PR-AUC (Average Precision)")

    axes[1].bar(
        table["experiment"],
        table["inflation"],
        color=colors,
    )

    axes[1].axhline(
        0, color="black", linewidth=0.8
    )

    axes[1].set_title("Leakage Inflation")
    axes[1].set_ylabel("Leaked AP minus causal AP")

    for ax in axes:

        ax.tick_params(
            axis="x", labelrotation=20
        )

        ax.grid(
            axis="y", alpha=0.2
        )

    fig.tight_layout()

    fig.savefig(
        RESULTS / "D1_leakage_inflation.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\n", table.to_string(index=False))
    print("\nLeakage experiment results saved.")


# ==================================================
# FULL BASELINE TRAINING
# ==================================================

def run_baselines(dataset_id):

    train, val, manifest = prepare_dataset(dataset_id)

    for seed in SEEDS:

        for config in ["A", "B", "C"]:

            output_path = (
                RESULTS
                / f"baseline_{dataset_id}_{config}_{seed}.json"
            )

            if output_path.exists():

                old = json.loads(
                    output_path.read_text()
                )

                if (
                    old["test_sha256"]
                    != manifest["test_sha256"]
                ):
                    raise RuntimeError(
                        "Saved result uses a different split."
                    )

                print(
                    f"Skipping completed "
                    f"{dataset_id}-{config}-{seed}"
                )

                continue

            print("\n" + "=" * 60)

            print(
                f"TRAINING {dataset_id} | "
                f"CONFIG {config} | SEED {seed}",
                flush=True,
            )

            print("=" * 60)

            if config == "A":

                result = run_config_a_feature_only_lgbm(
                    train,
                    val,
                    seed=seed,
                )

            elif config == "B":

                result = (
                    run_config_b_causal_rolling_lgbm_optuna(
                        train,
                        val,
                        n_trials=50,
                        seed=seed,
                    )
                )

            else:

                result = run_config_c_static_graphsage(
                    train,
                    val,
                    hidden_dim=64,
                    max_epochs=25,
                    patience=5,
                    seed=seed,
                    device="cpu",
                )

            row = {
                "dataset": dataset_id,
                "name": DATASETS[dataset_id],
                "config": config,
                "seed": seed,
                "test_sha256": manifest["test_sha256"],
                "train_seconds": float(
                    result["train_seconds"]
                ),
            }

            for key, value in result["val_metrics"].items():

                row[key] = clean_number(value)

            if config == "B":

                row["optuna_trials"] = 50
                row["best_params"] = result["best_params"]

                row["feature_importances"] = (
                    result["feature_importances"]
                )

            if config == "C":

                row["best_epoch"] = int(
                    result["best_epoch"]
                )

            save_json(output_path, row)

            print(
                f"\nSAVED: {output_path.name}"
            )

            print("Validation AP:", row["pr_auc"])

            print(
                "Runtime:",
                round(row["train_seconds"], 2),
                "seconds",
            )

            del result
            gc.collect()

    del train, val
    gc.collect()



# LEADERBOARD


def generate_leaderboard():

    files = sorted(
        RESULTS.glob("baseline_D*_*.json")
    )

    if not files:

        print("No baseline results available yet.")
        return

    rows = []

    for path in files:

        result = json.loads(path.read_text())

        rows.append({
            "dataset": result["dataset"],
            "name": result["name"],
            "config": result["config"],
            "seed": result["seed"],
            "pr_auc": result["pr_auc"],
            "recall_at_1pct": result["recall_at_1pct"],
            "pr_auc_seen": result["pr_auc_seen"],
            "pr_auc_unseen": result["pr_auc_unseen"],
            "train_seconds": result["train_seconds"],
        })

    frame = pd.DataFrame(rows)

    metrics = [
        "pr_auc",
        "recall_at_1pct",
        "pr_auc_seen",
        "pr_auc_unseen",
        "train_seconds",
    ]

    for metric in metrics:

        frame[metric] = pd.to_numeric(
            frame[metric],
            errors="coerce",
        )

    frame.to_csv(
        RESULTS / "baseline_runs.csv",
        index=False,
        na_rep="N/A",
    )

    leaderboard = (
        frame.groupby(["dataset", "config"])[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )

    leaderboard.columns = [
        "_".join(
            filter(None, column)
        )
        if isinstance(column, tuple)
        else column
        for column in leaderboard.columns
    ]

    leaderboard.to_csv(
        RESULTS / "validation_leaderboard.csv",
        index=False,
        na_rep="N/A",
    )

    print("\nVALIDATION LEADERBOARD\n")

    print(
        leaderboard[
            [
                "dataset",
                "config",
                "pr_auc_mean",
                "pr_auc_std",
                "recall_at_1pct_mean",
                "pr_auc_seen_mean",
                "pr_auc_unseen_mean",
                "train_seconds_mean",
            ]
        ].to_string(index=False)
    )

    print(
        f"\nCompleted baseline runs: "
        f"{len(frame)}/24"
    )

    print("\nConfig B vs Config A:")

    for dataset_id in DATASETS:

        subset = frame[
            frame["dataset"] == dataset_id
        ]

        a = subset[subset["config"] == "A"]
        b = subset[subset["config"] == "B"]

        if len(a) == 2 and len(b) == 2:

            difference = (
                b["pr_auc"].mean()
                - a["pr_auc"].mean()
            )

            print(
                f"{dataset_id}: "
                f"B - A = {difference:+.6f}"
            )



# COMMAND-LINE ENTRY POINT


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=[
            "prepare",
            "leakage",
            "baselines",
            "summary",
            "all",
        ],
        required=True,
    )

    parser.add_argument(
        "--dataset",
        choices=list(DATASETS) + ["all"],
        default="all",
    )

    args = parser.parse_args()

    selected = (
        list(DATASETS)
        if args.dataset == "all"
        else [args.dataset]
    )

    if args.stage in ["prepare", "all"]:

        for dataset_id in selected:

            prepare_dataset(dataset_id)
            gc.collect()

    if args.stage in ["leakage", "all"]:

        run_leakage_experiments()

    if args.stage in ["baselines", "all"]:

        for dataset_id in selected:

            run_baselines(dataset_id)

        generate_leaderboard()

    if args.stage == "summary":

        generate_leaderboard()


if __name__ == "__main__":
    main()
