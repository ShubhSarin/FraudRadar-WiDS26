"""Chronological boundary-snapped splits, SHA-256 manifests, and imbalanced fraud metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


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



import hashlib
from sklearn.metrics import average_precision_score


def _compute_test_hash(stream: TemporalStream) -> str:
    hasher = hashlib.sha256()

    for arr in (stream.src, stream.dst, stream.t, stream.y):
        hasher.update(
            np.ascontiguousarray(arr, dtype="<i8").tobytes()
        )

    return hasher.hexdigest()


def strict_chronological_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[TemporalStream, TemporalStream, TemporalStream, dict[str, Any]]:

    if not (
        0 < val_ratio < 1
        and 0 < test_ratio < 1
        and val_ratio + test_ratio < 1
    ):
        raise ValueError("Invalid split ratios.")

    n = stream.num_events

    if n < 3:
        raise ValueError("Insufficient events for splitting.")

    # Stable chronological sorting
    if np.any(stream.t[1:] < stream.t[:-1]):
        order = np.argsort(stream.t, kind="stable")

        stream = TemporalStream(
            src=stream.src[order],
            dst=stream.dst[order],
            t=stream.t[order],
            msg=stream.msg[order],
            y=stream.y[order],
        )

    t = stream.t

    # Nominal 70% and 85% boundaries
    val_start = int(n * (1 - val_ratio - test_ratio))
    test_start = int(n * (1 - test_ratio))

    if not 0 < val_start < test_start < n:
        raise ValueError("Nominal split contains an empty partition.")

    # Snap boundaries forward to eliminate timestamp ties
    val_start = int(
        np.searchsorted(t, t[val_start - 1], side="right")
    )

    test_start = int(
        np.searchsorted(t, t[test_start - 1], side="right")
    )

    if not 0 < val_start < test_start < n:
        raise ValueError(
            "Cannot create three non-empty chronological splits."
        )

    # Create independent partitions
    train = stream.slice_events(0, val_start)
    val = stream.slice_events(val_start, test_start)
    test = stream.slice_events(test_start, n)

    # Verify strict chronological separation
    if not (
        train.t.max() < val.t.min()
        and val.t.max() < test.t.min()
    ):
        raise ValueError("Chronological split violation.")

    seen_train_nodes = np.union1d(
        train.src, train.dst
    ).astype(int).tolist()

    # Generate locked test manifest
    manifest = {
        "num_events": int(n),
        "val_start_idx": int(val_start),
        "test_start_idx": int(test_start),
        "t_train_max": int(train.t.max()),
        "t_val_min": int(val.t.min()),
        "t_val_max": int(val.t.max()),
        "t_test_min": int(test.t.min()),
        "test_sha256": _compute_test_hash(test),
        "seen_train_nodes": seen_train_nodes,
    }

    return train, val, test, manifest


def verify_test_manifest(
    test_stream: TemporalStream,
    manifest: dict[str, Any],
) -> None:

    if test_stream.num_events == 0:
        raise ValueError("Test stream is empty.")

    expected_count = (
        manifest["num_events"] - manifest["test_start_idx"]
    )

    if test_stream.num_events != expected_count:
        raise ValueError("Test manifest event count mismatch.")

    if int(test_stream.t.min()) != manifest["t_test_min"]:
        raise ValueError("Test manifest timestamp mismatch.")

    current_hash = _compute_test_hash(test_stream)

    if current_hash != manifest["test_sha256"]:
        raise ValueError("Test manifest SHA-256 hash mismatch.")


def compute_fraud_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    seen_train_nodes: set[int],
    top_alert_frac: float = 0.01,
) -> dict[str, float]:

    y_true = np.asarray(y_true).reshape(-1)
    y_score = np.asarray(y_score).reshape(-1)
    src = np.asarray(src).reshape(-1)
    dst = np.asarray(dst).reshape(-1)

    n = len(y_true)

    if not (n == len(y_score) == len(src) == len(dst)):
        raise ValueError("Input arrays must have equal lengths.")

    if n == 0:
        raise ValueError("Cannot evaluate an empty stream.")

    if not 0 < top_alert_frac <= 1:
        raise ValueError("Invalid top alert fraction.")

    def safe_average_precision(labels, scores):
        if len(labels) == 0 or not np.any(labels == 1):
            return float("nan")

        return float(
            average_precision_score(labels, scores)
        )

    # Overall PR-AUC
    pr_auc = safe_average_precision(y_true, y_score)

    # Recall at top 1% alerts
    k = max(1, int(top_alert_frac * n))

    top_indices = np.argsort(
        -y_score, kind="stable"
    )[:k]

    total_positives = int(np.sum(y_true == 1))
    captured_positives = int(
        np.sum(y_true[top_indices] == 1)
    )

    recall_at_1pct = (
        captured_positives / total_positives
        if total_positives > 0
        else 0.0
    )

    # Seen and unseen node masks
    seen_nodes = np.asarray(
        list(seen_train_nodes), dtype=np.int64
    )

    seen_mask = (
        np.isin(src, seen_nodes)
        & np.isin(dst, seen_nodes)
    )

    unseen_mask = ~seen_mask

    pr_auc_seen = safe_average_precision(
        y_true[seen_mask],
        y_score[seen_mask],
    )

    pr_auc_unseen = safe_average_precision(
        y_true[unseen_mask],
        y_score[unseen_mask],
    )

    return {
        "pr_auc": pr_auc,
        "recall_at_1pct": float(recall_at_1pct),
        "pr_auc_seen": pr_auc_seen,
        "pr_auc_unseen": pr_auc_unseen,
    }
