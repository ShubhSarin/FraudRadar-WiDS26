"""Week 1 Baseline Interfaces: Config A, Config B (Optuna), and Config C (Static GraphSAGE)."""

from __future__ import annotations

from typing import Any
import time

import numpy as np
import lightgbm as lgb
import optuna

from sklearn.metrics import average_precision_score

from stubs.causal_features import extract_causal_rolling_features
from stubs.splits_and_metrics import (TemporalStream,compute_fraud_metrics)

import copy
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from stubs.splits_and_metrics import compute_fraud_metrics


def run_config_a_feature_only_lgbm(
    train: TemporalStream,
    val: TemporalStream,
    seed: int = 42,
) -> dict[str, Any]:
    X_train = np.asarray(train.msg, dtype=np.float32)
    X_val = np.asarray(val.msg, dtype=np.float32)

    y_train = np.asarray(train.y, dtype=np.int64)
    y_val = np.asarray(val.y, dtype=np.int64)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        scale_pos_weight=1.0,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )

    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start_time
    val_probs = model.predict_proba(X_val)[:, 1]
    seen_nodes = set(np.concatenate([train.src, train.dst]).tolist())

    val_metrics = compute_fraud_metrics(
        y_true=y_val,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_nodes,
        top_alert_frac=0.01,
    )

    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "model": model,
        "train_seconds": float(train_seconds),
    }


def run_config_b_causal_rolling_lgbm_optuna(
    train: TemporalStream,
    val: TemporalStream,
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    n_train = len(train.y)
    combined_src = np.concatenate([train.src, val.src])
    combined_dst = np.concatenate([train.dst, val.dst])
    combined_t = np.concatenate([train.t, val.t])

    start_time = time.perf_counter()
    rolling_features, rolling_feature_names = (extract_causal_rolling_features(combined_src,combined_dst,combined_t,))

    rolling_features = np.asarray(rolling_features,dtype=np.float32)

    rolling_train = rolling_features[:n_train]
    rolling_val = rolling_features[n_train:]

    X_train = np.concatenate([np.asarray(train.msg, dtype=np.float32),rolling_train,],axis=1)

    X_val = np.concatenate([np.asarray(val.msg, dtype=np.float32),rolling_val],axis=1)

    y_train = np.asarray(train.y, dtype=np.int32)
    y_val = np.asarray(val.y, dtype=np.int32)

    feature_names = ([f"raw_{i}" for i in range(train.msg.shape[1])]+ list(rolling_feature_names))

    def objective(trial):

        params = {
            "objective": "binary",
            "metric": "average_precision",
            "verbosity": -1,
            "n_jobs": -1,

            "n_estimators": 500,

            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),

            "num_leaves": trial.suggest_int("num_leaves", 8, 64),

            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),

            "subsample": trial.suggest_float("subsample", 0.6, 1.0),

            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),

            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 25.0),

            "subsample_freq": 1,
            "random_state": seed,
        }

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, val_probs)
        return float(score)

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize",sampler=sampler)

    study.optimize(objective,n_trials=n_trials,show_progress_bar=False)

    best_params = study.best_params.copy()

    final_params = {
        **best_params,
        "objective": "binary",
        "n_estimators": 500,
        "subsample_freq": 1,
        "verbosity": -1,
        "n_jobs": -1,
        "random_state": seed,
    }

    model = lgb.LGBMClassifier(**final_params)

    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]

    seen_nodes = set(np.concatenate([train.src, train.dst]).tolist())

    val_metrics = compute_fraud_metrics(
        y_true=y_val,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_nodes,
        top_alert_frac=0.01,
    )

    feature_importances = {
        name: int(importance)
        for name, importance in zip(
            feature_names,
            model.feature_importances_,
        )
    }

    train_seconds = time.perf_counter() - start_time

    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "best_params": best_params,
        "feature_importances": feature_importances,
        "model": model,
        "train_seconds": float(train_seconds),
        "optuna_best_value": float(study.best_value),
        "optuna_study": study,
        "feature_names": feature_names,
    }



def run_config_c_static_graphsage(
    train: TemporalStream,
    val: TemporalStream,
    hidden_dim: int = 64,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    start_time = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    requested_device = torch.device(device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = requested_device

    train_nodes = np.unique(
        np.concatenate([train.src, train.dst])
    ).astype(np.int64)

    num_nodes = len(train_nodes)

    train_src = np.searchsorted(train_nodes, train.src)
    train_dst = np.searchsorted(train_nodes, train.dst)

    edge_dim = train.msg.shape[1]

    train_msg = torch.as_tensor(train.msg,dtype=torch.float32,device=device)

    src_idx = torch.as_tensor(train_src,dtype=torch.long,device=device)

    dst_idx = torch.as_tensor(train_dst,dtype=torch.long,device=device)

    outgoing_sum = torch.zeros((num_nodes, edge_dim), dtype=torch.float32, device=device)
    incoming_sum = torch.zeros_like(outgoing_sum)

    outgoing_count = torch.zeros((num_nodes, 1), dtype=torch.float32, device=device)
    incoming_count = torch.zeros_like(outgoing_count)

    outgoing_sum.index_add_(0, src_idx, train_msg)
    incoming_sum.index_add_(0, dst_idx, train_msg)

    ones = torch.ones((len(train.y), 1), dtype=torch.float32, device=device)

    outgoing_count.index_add_(0, src_idx, ones)
    incoming_count.index_add_(0, dst_idx, ones)

    outgoing_mean = outgoing_sum / outgoing_count.clamp_min(1.0)
    incoming_mean = incoming_sum / incoming_count.clamp_min(1.0)

    node_features = torch.cat([outgoing_mean,incoming_mean,torch.log1p(outgoing_count),torch.log1p(incoming_count)],dim=1)

    node_input_dim = node_features.shape[1]

    edge_index = torch.cat([torch.stack([src_idx, dst_idx], dim=0),torch.stack([dst_idx, src_idx], dim=0)],dim=1)

    edge_index = torch.unique(edge_index, dim=1)

    neighbor_src = edge_index[0]
    neighbor_dst = edge_index[1]

    degree = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    degree.index_add_(0,neighbor_dst,torch.ones_like(neighbor_dst, dtype=torch.float32))

    class GraphSAGELayer(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()

            self.self_linear = nn.Linear(in_dim, out_dim)
            self.neighbor_linear = nn.Linear(in_dim, out_dim)

        def forward(self, x, edge_src, edge_dst, node_degree):
            # Aggregate neighboring node representations.
            neighbor_sum = torch.zeros_like(x)

            neighbor_sum.index_add_(0,edge_dst,x[edge_src])

            neighbor_mean = neighbor_sum / node_degree.clamp_min(1.0).unsqueeze(1)

            return (self.self_linear(x)+ self.neighbor_linear(neighbor_mean))

    class StaticGraphSAGE(nn.Module):
        def __init__(self, node_dim, edge_dim, hidden):
            super().__init__()

            self.sage1 = GraphSAGELayer(node_dim, hidden)
            self.sage2 = GraphSAGELayer(hidden, hidden)

            edge_input_dim = 4 * hidden + edge_dim

            self.edge_mlp = nn.Sequential(
                nn.Linear(edge_input_dim, hidden),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, hidden // 2 if hidden >= 2 else 1),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden // 2 if hidden >= 2 else 1, 1),
            )

        def encode(self, x, edge_src, edge_dst, node_degree):
            h = self.sage1(x, edge_src, edge_dst, node_degree)
            h = F.relu(h)

            h = self.sage2(h, edge_src, edge_dst, node_degree)
            h = F.relu(h)

            return h

        def classify_edges(self, h, src, dst, msg):
            h_src = h[src]
            h_dst = h[dst]

            edge_features = torch.cat([h_src,h_dst,torch.abs(h_src - h_dst),h_src * h_dst,msg],dim=1)

            return self.edge_mlp(edge_features).squeeze(1)

    model = StaticGraphSAGE(node_dim=node_input_dim,edge_dim=edge_dim,hidden=hidden_dim).to(device)

    val_src_pos = np.searchsorted(train_nodes, val.src)
    val_dst_pos = np.searchsorted(train_nodes, val.dst)

    val_src_seen = ((val_src_pos < num_nodes)& (train_nodes[np.minimum(val_src_pos, num_nodes - 1)] == val.src))
    val_dst_seen = ((val_dst_pos < num_nodes)& (train_nodes[np.minimum(val_dst_pos, num_nodes - 1)] == val.dst))

    val_src_pos = np.where(val_src_seen, val_src_pos, 0)
    val_dst_pos = np.where(val_dst_seen, val_dst_pos, 0)

    val_src_tensor = torch.as_tensor(
        val_src_pos, dtype=torch.long, device=device
    )
    val_dst_tensor = torch.as_tensor(val_dst_pos, dtype=torch.long, device=device)

    val_src_mask = torch.as_tensor(val_src_seen, dtype=torch.float32, device=device).unsqueeze(1)
    val_dst_mask = torch.as_tensor(val_dst_seen, dtype=torch.float32, device=device).unsqueeze(1)

    val_msg = torch.as_tensor(val.msg, dtype=torch.float32, device=device)

    y_train = torch.as_tensor(train.y, dtype=torch.float32, device=device)

    y_val = np.asarray(val.y, dtype=np.int64)

    num_positive = float(np.sum(train.y == 1))
    num_negative = float(np.sum(train.y == 0))

    pos_weight = torch.tensor([num_negative / max(num_positive, 1.0)],dtype=torch.float32,device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)

    def predict_validation():
        model.eval()

        with torch.no_grad():
            h = model.encode(node_features,neighbor_src,neighbor_dst,degree)

            h_src = h[val_src_tensor] * val_src_mask
            h_dst = h[val_dst_tensor] * val_dst_mask

            probabilities = []

            batch_size = 8192

            for begin in range(0, len(val.y), batch_size):
                end = min(begin + batch_size, len(val.y))

                logits = model.edge_mlp(
                    torch.cat([h_src[begin:end],h_dst[begin:end],torch.abs(h_src[begin:end] - h_dst[begin:end]),h_src[begin:end] * h_dst[begin:end],val_msg[begin:end]],dim=1)).squeeze(1)

                probabilities.append(torch.sigmoid(logits).cpu().numpy())

        return np.concatenate(probabilities)

    best_ap = -float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    rng = np.random.default_rng(seed)
    edge_batch_size = 8192
    n_train = len(train.y)

    for epoch in range(1, max_epochs + 1):
        model.train()

        permutation = rng.permutation(n_train)

        for begin in range(0, n_train, edge_batch_size):
            batch_indices = permutation[begin:begin + edge_batch_size]

            batch_idx = torch.as_tensor(batch_indices, dtype=torch.long, device=device)

            h = model.encode(node_features,neighbor_src,neighbor_dst,degree)

            logits = model.classify_edges(h,src_idx[batch_idx],dst_idx[batch_idx],train_msg[batch_idx])

            loss = criterion(logits,y_train[batch_idx])

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

        val_probs = predict_validation()

        val_ap = float(average_precision_score(y_val, val_probs))

        if val_ap > best_ap + 1e-7:
            best_ap = val_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_state)

    val_probs = predict_validation()

    seen_train_nodes = set(train_nodes.tolist())

    val_metrics = compute_fraud_metrics(
        y_true=y_val,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_train_nodes,
        top_alert_frac=0.01,
    )

    train_seconds = time.perf_counter() - start_time

    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "best_epoch": best_epoch,
        "train_seconds": train_seconds,
    }