
"""Week 1 baseline models for FraudRadar."""

from __future__ import annotations

from typing import Any
from time import perf_counter
import random

import numpy as np
import lightgbm as lgb
import optuna

import torch
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv
from sklearn.metrics import average_precision_score

from stubs.splits_and_metrics import (
    TemporalStream,
    compute_fraud_metrics,
)

from stubs.causal_features import (
    extract_causal_rolling_features,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_validation(train, val, probs):

    seen_nodes = set(
        np.union1d(train.src, train.dst).tolist()
    )

    return compute_fraud_metrics(
        val.y,
        probs,
        val.src,
        val.dst,
        seen_nodes,
    )


def positive_weight(y):

    positives = max(1, int(np.sum(y == 1)))
    negatives = int(np.sum(y == 0))

    return float(
        np.clip(negatives / positives, 1, 25)
    )


def check_chronology(train, val):

    if train.t.max() >= val.t.min():
        raise ValueError(
            "Training and validation timestamps overlap."
        )


# ==================================================
# CONFIG A: Feature-only LightGBM
# ==================================================

def run_config_a_feature_only_lgbm(
    train: TemporalStream,
    val: TemporalStream,
    seed: int = 42,
) -> dict[str, Any]:

    set_seed(seed)
    check_chronology(train, val)

    start = perf_counter()

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        scale_pos_weight=positive_weight(train.y),
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    model.fit(
        train.msg,
        train.y,
        eval_set=[(val.msg, val.y)],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(30, verbose=False)
        ],
    )

    val_probs = model.predict_proba(
        val.msg
    )[:, 1]

    return {
        "val_probs": val_probs,
        "val_metrics": evaluate_validation(
            train, val, val_probs
        ),
        "model": model,
        "train_seconds": perf_counter() - start,
    }


# ==================================================
# CONFIG B: Causal Rolling LightGBM + Optuna
# ==================================================

def run_config_b_causal_rolling_lgbm_optuna(
    train: TemporalStream,
    val: TemporalStream,
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:

    set_seed(seed)
    check_chronology(train, val)

    start = perf_counter()

    # Process train and validation chronologically.
    # No test data is used.
    all_src = np.concatenate(
        [train.src, val.src]
    )

    all_dst = np.concatenate(
        [train.dst, val.dst]
    )

    all_t = np.concatenate(
        [train.t, val.t]
    )

    rolling_features, rolling_names = (
        extract_causal_rolling_features(
            all_src, all_dst, all_t
        )
    )

    n_train = train.num_events

    X_train = np.concatenate(
        [
            train.msg,
            rolling_features[:n_train],
        ],
        axis=1,
    )

    X_val = np.concatenate(
        [
            val.msg,
            rolling_features[n_train:],
        ],
        axis=1,
    )

    feature_names = [
        f"raw_feature_{i}"
        for i in range(train.msg.shape[1])
    ] + rolling_names

    base_params = {
        "objective": "binary",
        "random_state": seed,
        "n_jobs": 4,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
        "subsample_freq": 1,
    }

    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 600
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.15,
                log=True,
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 63
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 20, 150
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-4, 10.0,
                log=True,
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-4, 10.0,
                log=True,
            ),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, 25.0,
                log=True,
            ),
        }

        model = lgb.LGBMClassifier(
            **base_params,
            **params,
        )

        model.fit(
            X_train,
            train.y,
            eval_set=[(X_val, val.y)],
            eval_metric="average_precision",
            callbacks=[
                lgb.early_stopping(
                    25, verbose=False
                )
            ],
        )

        probs = model.predict_proba(
            X_val
        )[:, 1]

        return float(
            average_precision_score(
                val.y, probs
            )
        )

    optuna.logging.set_verbosity(
        optuna.logging.WARNING
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed
        ),
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=True,
    )

    best_params = study.best_params

    model = lgb.LGBMClassifier(
        **base_params,
        **best_params,
    )

    model.fit(
        X_train,
        train.y,
        eval_set=[(X_val, val.y)],
        eval_metric="average_precision",
        callbacks=[
            lgb.early_stopping(
                25, verbose=False
            )
        ],
    )

    val_probs = model.predict_proba(
        X_val
    )[:, 1]

    importances = model.booster_.feature_importance(
        importance_type="gain"
    )

    feature_importances = {
        name: float(value)
        for name, value in zip(
            feature_names,
            importances,
        )
    }

    feature_importances = dict(
        sorted(
            feature_importances.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    return {
        "val_probs": val_probs,
        "val_metrics": evaluate_validation(
            train, val, val_probs
        ),
        "best_params": best_params,
        "feature_importances": feature_importances,
        "model": model,
        "train_seconds": perf_counter() - start,
    }


# ==================================================
# CONFIG C: Static GraphSAGE
# ==================================================

class StaticGraphSAGE(nn.Module):

    def __init__(
        self,
        node_dim,
        edge_dim,
        hidden_dim=64,
    ):

        super().__init__()

        self.conv1 = SAGEConv(
            node_dim, hidden_dim
        )

        self.conv2 = SAGEConv(
            hidden_dim, hidden_dim
        )

        self.edge_mlp = nn.Sequential(
            nn.Linear(
                hidden_dim * 2 + edge_dim,
                hidden_dim,
            ),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(
                hidden_dim,
                hidden_dim // 2,
            ),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def encode(self, x, edge_index):

        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = F.dropout(
            x,
            p=0.2,
            training=self.training,
        )

        return self.conv2(x, edge_index)

    def decode(self, z, src, dst, msg):

        edge_features = torch.cat(
            [z[src], z[dst], msg],
            dim=-1,
        )

        return self.edge_mlp(
            edge_features
        ).squeeze(-1)


def run_config_c_static_graphsage(
    train: TemporalStream,
    val: TemporalStream,
    hidden_dim: int = 64,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:

    set_seed(seed)
    check_chronology(train, val)

    start = perf_counter()

    device = torch.device(device)

    num_nodes = int(
        max(
            train.src.max(),
            train.dst.max(),
            val.src.max(),
            val.dst.max(),
        )
    ) + 1

    # Construct adjacency exclusively from train.
    edge_index = torch.tensor(
        np.stack([train.src, train.dst]),
        dtype=torch.long,
        device=device,
    )

    # Undirected message passing using train edges only.
    edge_index = torch.cat(
        [
            edge_index,
            edge_index.flip(0),
        ],
        dim=1,
    )

    edge_index = torch.unique(
        edge_index,
        dim=1,
    )

    # Train-only node statistics
    out_degree = np.bincount(
        train.src,
        minlength=num_nodes,
    )

    in_degree = np.bincount(
        train.dst,
        minlength=num_nodes,
    )

    node_features = np.column_stack(
        [
            np.log1p(out_degree),
            np.log1p(in_degree),
            np.log1p(
                out_degree + in_degree
            ),
            (
                out_degree + in_degree > 0
            ).astype(np.float32),
        ]
    ).astype(np.float32)

    x = torch.tensor(
        node_features,
        dtype=torch.float32,
        device=device,
    )

    # Normalize edge features using training data only.
    mean = train.msg.mean(
        axis=0, dtype=np.float64
    )

    std = train.msg.std(
        axis=0, dtype=np.float64
    )

    std = np.maximum(std, 1e-6)

    train_msg = torch.tensor(
        (train.msg - mean) / std,
        dtype=torch.float32,
        device=device,
    )

    val_msg = torch.tensor(
        (val.msg - mean) / std,
        dtype=torch.float32,
        device=device,
    )

    train_src = torch.tensor(
        train.src,
        dtype=torch.long,
        device=device,
    )

    train_dst = torch.tensor(
        train.dst,
        dtype=torch.long,
        device=device,
    )

    val_src = torch.tensor(
        val.src,
        dtype=torch.long,
        device=device,
    )

    val_dst = torch.tensor(
        val.dst,
        dtype=torch.long,
        device=device,
    )

    train_y = torch.tensor(
        train.y,
        dtype=torch.float32,
        device=device,
    )

    model = StaticGraphSAGE(
        node_dim=x.shape[1],
        edge_dim=train.msg.shape[1],
        hidden_dim=hidden_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003,
        weight_decay=1e-4,
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight(train.y),
            dtype=torch.float32,
            device=device,
        )
    )

    best_ap = -1.0
    best_epoch = 0
    best_probs = None
    best_state = None
    stale_epochs = 0

    batch_size = 4096

    for epoch in range(1, max_epochs + 1):

        model.train()
        optimizer.zero_grad()

        z = model.encode(x, edge_index)

        order = torch.randperm(
            train.num_events,
            device=device,
        )

        epoch_loss = 0.0

        # Chunk edge decoding to limit memory usage.
        # Accumulate gradients into shared embeddings.
        z_detached = (
            z.detach().requires_grad_(True)
        )

        for i in range(
            0, train.num_events, batch_size
        ):

            idx = order[i:i + batch_size]

            logits = model.decode(
                z_detached,
                train_src[idx],
                train_dst[idx],
                train_msg[idx],
            )

            loss = criterion(
                logits,
                train_y[idx],
            )

            weight = (
                len(idx) / train.num_events
            )

            (loss * weight).backward()

            epoch_loss += (
                loss.item() * weight
            )

        z.backward(z_detached.grad)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        optimizer.step()

        # Validation: same train-only adjacency
        model.eval()

        with torch.no_grad():

            z_val = model.encode(
                x, edge_index
            )

            predictions = []

            for i in range(
                0, val.num_events, batch_size
            ):

                sl = slice(i, i + batch_size)

                logits = model.decode(
                    z_val,
                    val_src[sl],
                    val_dst[sl],
                    val_msg[sl],
                )

                predictions.append(
                    torch.sigmoid(logits)
                    .cpu()
                    .numpy()
                )

            val_probs = np.concatenate(
                predictions
            )

        ap = float(
            average_precision_score(
                val.y, val_probs
            )
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Val AP: {ap:.6f}"
        )

        if ap > best_ap:

            best_ap = ap
            best_epoch = epoch
            best_probs = val_probs.copy()

            best_state = {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

            stale_epochs = 0

        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            print("Early stopping.")
            break

    model.load_state_dict(best_state)

    return {
        "val_probs": best_probs,
        "val_metrics": evaluate_validation(
            train, val, best_probs
        ),
        "best_epoch": best_epoch,
        "model": model,
        "train_seconds": perf_counter() - start,
    }
