"""Chronological boundary-snapped splits, SHA-256 manifests, and imbalanced fraud metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import hashlib

@dataclass
class TemporalStream:
    """Framework-agnostic container for a continuous-time interaction stream.

    Maps 1-to-1 with `torch_geometric.data.TemporalData(src, dst, t, msg, y)`.
    """

    src: np.ndarray  # shape: (E,), int64
    dst: np.ndarray  # shape: (E,), int64
    t: np.ndarray  # shape: (E,), int64 (elapsed seconds, monotonic non-decreasing)
    msg: np.ndarray  # shape: (E, D), float32
    y: np.ndarray  # shape: (E,), int64 in {0, 1}

    @property
    def num_events(self) -> int:
        return int(len(self.t))

    @property
    def num_nodes(self) -> int:
        if self.num_events == 0:
            return 0
        return int(max(self.src.max(), self.dst.max()) + 1)

    def slice_events(self, start: int, end: int) -> "TemporalStream":
        return TemporalStream(
            src=self.src[start:end].copy(),
            dst=self.dst[start:end].copy(),
            t=self.t[start:end].copy(),
            msg=self.msg[start:end].copy(),
            y=self.y[start:end].copy(),
        )


def strict_chronological_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[TemporalStream, TemporalStream, TemporalStream, dict[str, Any]]:
    """Split `stream` into (train, val, test, manifest) with strict timestamp separation.

    Requirements:
    1. Stable-sort `stream` by `t` if not already monotonic non-decreasing.
    2. Compute nominal split indices at `1 - val_ratio - test_ratio` (70%) and
       `1 - test_ratio` (85%), then snap each boundary forward so that:
           train.t.max() < val.t.min()   AND   val.t.max() < test.t.min()
       even when multiple interactions share the exact same integer-second timestamp!
    3. Build and return a `manifest` dictionary containing at least:
       - `"num_events"`: int
       - `"val_start_idx"`: int
       - `"test_start_idx"`: int
       - `"t_train_max"`: int
       - `"t_val_min"`: int
       - `"t_val_max"`: int
       - `"t_test_min"`: int
       - `"test_sha256"`: str (hex SHA-256 digest over test `src`, `dst`, `t`, `y`)
       - `"seen_train_nodes"`: set[int] or sorted list[int] of all nodes in `train`
    """
    n=stream.num_events
    if n==0:
        raise ValueError("Cannot split an empty stream.")
    if not (0<val_ratio<1 and 0 <test_ratio <1 and val_ratio+test_ratio<1):
        raise ValueError("val_ratio and test_ratio must be in (0,1) and sum to < 1.")

    order=np.argsort(stream.t,kind='stable')
    sorted_stream=TemporalStream(
        src=stream.src[order],
        dst=stream.dst[order],
        t=stream.t[order],
        msg=stream.msg[order],
        y=stream.y[order]
    )
    train_idx=int(n*(1-val_ratio -test_ratio))
    test_idx=int(n*(1-test_ratio))

    while train_idx<n and train_idx>0:
        if sorted_stream.t[train_idx]==sorted_stream.t[train_idx-1]:
            train_idx=train_idx+1
        else:
            break
    while test_idx<n and test_idx>0:
        if sorted_stream.t[test_idx]==sorted_stream.t[test_idx-1]:
                    test_idx=test_idx+1
        else:
            break 
    if not (0 < train_idx < test_idx < n):
        raise ValueError("Timestamp snapping produced an empty split.")

    train=sorted_stream.slice_events(0,train_idx)
    val=sorted_stream.slice_events(train_idx,test_idx)
    test=sorted_stream.slice_events(test_idx,n)
    assert train.t.max()<val.t.min() and val.t.max()<test.t.min()

    hasher = hashlib.sha256()
    for arr in [test.src, test.dst, test.t, test.y]:
        hasher.update(np.ascontiguousarray(arr).tobytes())

    manifest={
        "num_events":n,
        "val_start_idx":train_idx,
        "test_start_idx":test_idx,
        "t_train_max":int(train.t.max()),
        "t_val_min":int(val.t.min()),
        "t_val_max":int(val.t.max()),
        "t_test_min":int(test.t.min()),
        "test_sha256":hasher.hexdigest(),
        "seen_train_nodes":sorted(
            int(x) for x in np.unique(np.concatenate([train.src, train.dst]))),
    }
    return train, val, test, manifest
    raise NotImplementedError("Implement strict_chronological_split in Week 1 (Days 1-2).")


def verify_test_manifest(test_stream: TemporalStream, manifest: dict[str, Any]) -> None:
    """Verify `test_stream` matches `manifest['test_sha256']` and `manifest['t_test_min']`.

    Raises:
        ValueError: If `test_stream` timestamps or SHA-256 digest do not match `manifest`.
    """
    if test_stream.num_events==0:
        raise ValueError("Teast Stream is empty!!")
    if int(test_stream.t.min())!=manifest['t_test_min']:
        raise ValueError('Test timestamp does not match manifest!!')

    hasher = hashlib.sha256()
    for arr in [test_stream.src, test_stream.dst, test_stream.t, test_stream.y]:
        hasher.update(np.ascontiguousarray(arr).tobytes())
    if hasher.hexdigest() != manifest["test_sha256"]:
        raise ValueError("Test data does not match manifest.")
    # raise NotImplementedError("Implement verify_test_manifest in Week 1 (Days 1-2).")

from sklearn.metrics import average_precision_score
def compute_fraud_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    seen_train_nodes: set[int],
    top_alert_frac: float = 0.01,
) -> dict[str, float]:
    """Compute imbalanced anomaly detection metrics without ROC-AUC theater.

    Requirements:
    - `"pr_auc"`: Overall step-wise Average Precision (`sklearn.metrics.average_precision_score`).
      NEVER use trapezoidal `auc(recall, precision)`.
    - `"recall_at_1pct"`: Fraction of all true positives (`y_true == 1`) captured inside the
      highest-scoring `max(1, int(top_alert_frac * len(y_score)))` predictions.
    - `"pr_auc_seen"`: `average_precision_score` on transductive events where BOTH `src[i]`
      AND `dst[i]` belong to `seen_train_nodes` (`float("nan")` if 0 positives in subset).
    - `"pr_auc_unseen"`: `average_precision_score` on inductive events where `src[i]` OR
      `dst[i]` was NEVER seen in `seen_train_nodes` (`float("nan")` if 0 positives in subset).
    """
    pr_auc=average_precision_score(y_true, y_score)
    k=max(1,int(top_alert_frac*len(y_score)))
    top_idx=np.argsort(-y_score,kind='stable')[:k]

    total_fraud=np.sum(y_true == 1)
    predicted_fraud = np.sum(y_true[top_idx] == 1)
    recall_at_1pct = (
    predicted_fraud / total_fraud if total_fraud >0 else float("nan"))
    
    seen_mask=np.array([
        (s in seen_train_nodes) and (d in seen_train_nodes)
        for s, d in zip(src,dst)
    ])
    unseen_mask = ~seen_mask

    if np.sum(y_true[seen_mask]==1) > 0:
        pr_auc_seen=average_precision_score(
            y_true[seen_mask], y_score[seen_mask]
        )
    else:
        pr_auc_seen=float("nan")

    if np.sum(y_true[unseen_mask]==1)>0:
        pr_auc_unseen=average_precision_score(
            y_true[unseen_mask],y_score[unseen_mask]
        )
    else:
        pr_auc_unseen=float("nan")

    return {
        "pr_auc": float(pr_auc),
        "recall_at_1pct": float(recall_at_1pct),
        "pr_auc_seen": float(pr_auc_seen),
        "pr_auc_unseen": float(pr_auc_unseen),
    }
    raise NotImplementedError("Implement compute_fraud_metrics in Week 1 (Days 1-2).")


