"""Week 1 Baseline Interfaces: Config A, Config B (Optuna), and Config C (Static GraphSAGE)."""

from __future__ import annotations

from typing import Any
import numpy as np
import time
import optuna
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from lightgbm import LGBMClassifier
from stubs.causal_features import extract_causal_rolling_features
from stubs.splits_and_metrics import compute_fraud_metrics

from stubs.splits_and_metrics import TemporalStream
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import SAGEConv

def run_config_a_feature_only_lgbm(
    train: TemporalStream,
    val: TemporalStream,
    seed: int = 42,
) -> dict[str, Any]:

    X_train=train.msg
    X_val=val.msg

    y_train=train.y
    y_val=val.y
    num_fraud=np.sum(y_train==1)
    num_normal=np.sum(y_train==0)

    if num_fraud==0:
        raise ValueError("Training data contains no fraud events.")

    scale_pos_weight=num_normal/num_fraud

    model = LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        verbosity=-1,
        n_jobs=-1)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds=time.perf_counter()-start_time
    val_probs=model.predict_proba(X_val)[:,1]
    seen_train_nodes = set(train.src.tolist()) | set(train.dst.tolist())
    val_metrics=compute_fraud_metrics(
        y_true=val.y,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_train_nodes)
    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "model": model,
        "train_seconds": float(train_seconds)}


def run_config_b_causal_rolling_lgbm_optuna(
    train: TemporalStream,
    val: TemporalStream,
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Config B (Primary Tabular Baseline): LightGBM + Optuna (`n_trials=50`) trained on
    raw edge features `msg` concatenated with strictly causal `1h / 24h / 7d` rolling stats.

    Causality Note:
        When computing causal rolling features for `val`, stream `train` + `val` in order
        so `val` nodes retain their true prior `train` history without ever peeking forward!

    Returns:
        Dict containing `"val_probs"`, `"val_metrics"`, `"best_params"`, `"feature_importances"`,
        `"model"`, and `"train_seconds"`.
    """
    raise NotImplementedError("Implement Config B (Causal Rolling LightGBM + Optuna) in Week 1 (Days 5-6).")


def run_config_b_causal_rolling_lgbm_optuna(
    train: TemporalStream,
    val: TemporalStream,
    n_trials: int = 50,
    seed: int = 42,
) -> dict[str, Any]:

    start_time=time.perf_counter()

    src_all=np.concatenate([train.src, val.src])
    dst_all=np.concatenate([train.dst, val.dst])
    t_all=np.concatenate([train.t, val.t])

    rolling_features, feature_names = extract_causal_rolling_features(
        src_all, dst_all, t_all)
    train_size = len(train.y)
    X_train = np.concatenate(
        [train.msg, rolling_features[:train_size]], axis=1)
    X_val = np.concatenate(
        [val.msg, rolling_features[train_size:]], axis=1)
    y_train=train.y
    y_val=val.y
    num_fraud=np.sum(y_train==1)
    num_normal=np.sum(y_train==0)
    if num_fraud==0:
        raise ValueError("Training data contains no fraud events.")
    scale_pos_weight = num_normal / num_fraud
    def objective(trial):

        params = {
            "objective": "binary",
            "n_estimators": 500,
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.15, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 100),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 100
            ),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.7, 1.0
            ),
            "scale_pos_weight": scale_pos_weight,
            "random_state": seed,
            "verbosity": -1,
            "n_jobs": -1,
            "subsample_freq":1,}

        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, val_probs)

    study=optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed))

    study.optimize(objective, n_trials=n_trials)
    best_params=study.best_params

    final_model = LGBMClassifier(
        **best_params,
        objective="binary",
        n_estimators=500,
        scale_pos_weight=scale_pos_weight,
        random_state=seed,
        verbosity=-1,
        n_jobs=-1)

    final_model.fit(X_train, y_train)
    val_probs = final_model.predict_proba(X_val)[:, 1]

    seen_train_nodes=set(train.src.tolist()) | set(train.dst.tolist())

    val_metrics = compute_fraud_metrics(
        y_true=val.y,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_train_nodes)

    all_feature_names=[
        f"raw_{i}" for i in range(train.msg.shape[1])
    ] + feature_names
    feature_importances=dict(zip(all_feature_names,final_model.feature_importances_.tolist()))
    train_seconds=time.perf_counter()-start_time

    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "best_params": best_params,
        "feature_importances": feature_importances,
        "model": final_model,
        "train_seconds": float(train_seconds)}



class StaticGraphSAGE(nn.Module):

    def __init__(self, node_input_dim, edge_input_dim, hidden_dim):
        super().__init__()
        self.conv1=SAGEConv(node_input_dim, hidden_dim)
        self.conv2=SAGEConv(hidden_dim, hidden_dim)


        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4 + edge_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim,1))
    def forward(self, node_x, edge_index, src, dst, edge_msg):
        x=self.conv1(node_x, edge_index)
        x=F.relu(x)
        x=self.conv2(x, edge_index)
        x=F.relu(x)

       
        src_emb = x[src]
        dst_emb = x[dst]

       
        edge_features = torch.cat([
            src_emb,
            dst_emb,
            torch.abs(src_emb - dst_emb),
            src_emb * dst_emb,
            edge_msg
        ], dim=1)
        logits = self.edge_mlp(edge_features)
        return logits.squeeze(-1)
    
def run_config_c_static_graphsage(
    train: TemporalStream,
    val: TemporalStream,
    hidden_dim: int = 64,
    max_epochs: int = 25,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Config C (Structural Bound): 2-layer Static GraphSAGE + edge anomaly MLP.

    Causality Rule:
        The static message-passing adjacency (`edge_index`) MUST be constructed exclusively
        from `train` edges (`t <= t_train_max`). Never include validation or test edges in
        the static graph structure! Optimize Focal Loss or weighted BCE with early stopping
        on validation `PR-AUC`.

    Returns:
        Dict containing `"val_probs"`, `"val_metrics"`, `"best_epoch"`, and `"train_seconds"`.
    """
    start_time = time.perf_counter()

   
    np.random.seed(seed)
    torch.manual_seed(seed)

  
    device = torch.device(device)


    num_nodes = int(max(
        train.src.max(),
        train.dst.max(),
        val.src.max(),
        val.dst.max()
    )) + 1
    train_src = torch.tensor(train.src, dtype=torch.long, device=device)
    train_dst = torch.tensor(train.dst, dtype=torch.long, device=device)
    train_msg = torch.tensor(train.msg, dtype=torch.float32, device=device)
    train_y = torch.tensor(train.y, dtype=torch.float32, device=device)

    val_src = torch.tensor(val.src, dtype=torch.long, device=device)
    val_dst = torch.tensor(val.dst, dtype=torch.long, device=device)
    val_msg = torch.tensor(val.msg, dtype=torch.float32, device=device)
    val_y = torch.tensor(val.y, dtype=torch.float32, device=device)

    edge_index = torch.stack([
        torch.cat([train_src, train_dst]),
        torch.cat([train_dst, train_src])
    ], dim=0)
    edge_dim = train.msg.shape[1]

    outgoing_sum = torch.zeros(
        (num_nodes, edge_dim), dtype=torch.float32, device=device
    )
    incoming_sum = torch.zeros_like(outgoing_sum)

    outgoing_count = torch.zeros(num_nodes, device=device)
    incoming_count = torch.zeros(num_nodes, device=device)

    outgoing_sum.index_add_(0, train_src, train_msg)
    incoming_sum.index_add_(0, train_dst, train_msg)

    outgoing_count.index_add_(
        0, train_src, torch.ones_like(train_src, dtype=torch.float32)
    )
    incoming_count.index_add_(
        0, train_dst, torch.ones_like(train_dst, dtype=torch.float32)
    )

    outgoing_mean = outgoing_sum / outgoing_count.clamp(min=1).unsqueeze(1)
    incoming_mean = incoming_sum / incoming_count.clamp(min=1).unsqueeze(1)
    node_x = torch.cat([
        outgoing_mean,
        incoming_mean,
        torch.log1p(outgoing_count).unsqueeze(1),
        torch.log1p(incoming_count).unsqueeze(1)
    ], dim=1)

    model = StaticGraphSAGE(
        node_input_dim=node_x.shape[1],
        edge_input_dim=edge_dim,
        hidden_dim=hidden_dim
    ).to(device)
    num_fraud=train_y.sum()
    num_normal=len(train_y)-num_fraud

    if num_fraud.item()==0:
        raise ValueError("Training data contains no fraud events.")

    pos_weight = (num_normal/num_fraud).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-4)
    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state = None
    patience_counter = 0

    for epoch in range(max_epochs):

        model.train()
        optimizer.zero_grad()

        train_logits = model(
            node_x,
            edge_index,
            train_src,
            train_dst,
            train_msg)

        loss=criterion(train_logits, train_y)
        loss.backward()
        optimizer.step()
        model.eval()

        with torch.no_grad():
            val_logits = model(
                node_x,
                edge_index,
                val_src,
                val_dst,
                val_msg)

            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_pr_auc = average_precision_score(
            val.y,
            val_probs)

        print(
            f"Epoch {epoch + 1}/{max_epochs} | "
            f"Loss: {loss.item():.4f} | "
            f"Val PR-AUC: {val_pr_auc:.4f}")
        if val_pr_auc > best_val_pr_auc:

            best_val_pr_auc = val_pr_auc
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()}

            patience_counter=0

        else:
            patience_counter+=1
        if patience_counter>=patience:
            print("Early stopping triggered.")
            break
    model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        val_logits = model(
            node_x,
            edge_index,
            val_src,
            val_dst,
            val_msg)

        val_probs = torch.sigmoid(val_logits).cpu().numpy()
    seen_train_nodes = set(train.src.tolist()) | set(train.dst.tolist())

    val_metrics = compute_fraud_metrics(
        y_true=val.y,
        y_score=val_probs,
        src=val.src,
        dst=val.dst,
        seen_train_nodes=seen_train_nodes)

    train_seconds = time.perf_counter() - start_time

    return {
        "val_probs": val_probs,
        "val_metrics": val_metrics,
        "best_epoch": best_epoch,
        "train_seconds": float(train_seconds)}