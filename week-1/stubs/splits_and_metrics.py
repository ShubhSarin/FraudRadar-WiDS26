"""Chronological boundary-snapped splits, SHA-256 manifests, and imbalanced fraud metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import hashlib
import sklearn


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
    timestamps = stream.t
    indices = np.argsort(timestamps, kind="stable")
    sortedsrc = stream.src[indices]
    sorteddst = stream.dst[indices]
    sortedt = stream.t[indices]
    sortedmsg = stream.msg[indices]
    sortedy = stream.y[indices]
    sortstream = TemporalStream(src= sortedsrc, dst= sorteddst, t= sortedt, msg= sortedmsg, y= sortedy)
    l = sortstream.num_events
    valstart = int(np.floor(l*(1-val_ratio-test_ratio)))
    teststart = int(np.floor(l*(1-test_ratio)))
    traint = sortedt[valstart - 1] 
    valstart = int(np.searchsorted(sortedt, traint, side = "right"))
    valt = sortedt[teststart - 1]
    teststart = int(np.searchsorted(sortedt, valt, side = "right"))
    trainStream = sortstream.slice_events(0,valstart)
    valStream = sortstream.slice_events(valstart, teststart)
    testStream = sortstream.slice_events(teststart, l)

    testsha = hashlib.sha256()
    testsha.update(testStream.src.tobytes())
    testsha.update(testStream.dst.tobytes())
    testsha.update(testStream.t.tobytes())
    testsha.update(testStream.y.tobytes())
    seen_nodes = np.union1d(trainStream.src, trainStream.dst)
    manifest = {"num_events": l, "val_start_idx": valstart, "test_start_idx": teststart, "t_train_max": trainStream.t.max(),"t_val_min": valStream.t.min(), "t_val_max": valStream.t.max(), "t_test_min": testStream.t.min(), "test_sha256":testsha.hexdigest(), "seen_train_nodes": set(seen_nodes.tolist())}
    return (trainStream, valStream, testStream, manifest)


def verify_test_manifest(test_stream: TemporalStream, manifest: dict[str, Any]) -> None:
    if (test_stream.t.min() == manifest["t_test_min"]):
        testsha = hashlib.sha256()
        testsha.update(test_stream.src.tobytes())
        testsha.update(test_stream.dst.tobytes())
        testsha.update(test_stream.t.tobytes())
        testsha.update(test_stream.y.tobytes())
        if (manifest["test_sha256"] == testsha.hexdigest()) :
            return
    raise ValueError("`test_stream` timestamps or SHA-256 digest do not match `manifest`.")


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

    if not (len(y_score) == len(src) == len(dst) == n):
        raise ValueError("y_true, y_score, src and dst must have equal lengths.")

    if n == 0:
        raise ValueError("Cannot compute metrics on an empty dataset.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only binary labels {0, 1}.")

    if not np.all(np.isfinite(y_score)):
        raise ValueError("y_score must contain only finite values.")

    if not 0 < top_alert_frac <= 1:
        raise ValueError("top_alert_frac must be in (0, 1].")

    pr_auc = float(
        sklearn.metrics.average_precision_score(y_true, y_score)
    )

    k = max(1, int(top_alert_frac * n))

    top_indices = np.argsort(y_score, kind="stable")[-k:]

    total_positives = np.count_nonzero(y_true == 1)

    if total_positives > 0:
        recall_at_1pct = float(
            np.count_nonzero(y_true[top_indices] == 1)
            / total_positives
        )
    else:
        recall_at_1pct = float("nan")

    seen_nodes = np.asarray(list(seen_train_nodes), dtype=np.int64)

    src_seen = np.isin(src, seen_nodes)
    dst_seen = np.isin(dst, seen_nodes)

    seen_mask = src_seen & dst_seen
    unseen_mask = ~seen_mask

    y_true_seen = y_true[seen_mask]
    y_score_seen = y_score[seen_mask]

    y_true_unseen = y_true[unseen_mask]
    y_score_unseen = y_score[unseen_mask]

    def calculate_ap(
        labels: np.ndarray,
        scores: np.ndarray,
    ) -> float:

        if len(labels) == 0 or not np.any(labels == 1):
            return float("nan")

        return float(
            sklearn.metrics.average_precision_score(labels, scores)
        )

    pr_auc_seen = calculate_ap(y_true_seen, y_score_seen)
    pr_auc_unseen = calculate_ap(y_true_unseen, y_score_unseen)

    return {
        "pr_auc": pr_auc,
        "recall_at_1pct": recall_at_1pct,
        "pr_auc_seen": pr_auc_seen,
        "pr_auc_unseen": pr_auc_unseen,
    }