
"""Deterministic LeakageGuard invariants and planted leakage traps."""

from __future__ import annotations

from typing import Callable
from collections import defaultdict
import copy
import random
import numpy as np

from stubs.splits_and_metrics import TemporalStream


class LeakageGuardError(AssertionError):
    """Raised whenever a temporal causality invariant is violated."""


class LeakageGuard:

    # Invariant 1: Chronological split validation
    @staticmethod
    def check_split_monotonicity(
        train: TemporalStream,
        val: TemporalStream,
        test: TemporalStream,
    ) -> None:

        for name, stream in [
            ("train", train),
            ("val", val),
            ("test", test),
        ]:
            if stream.num_events == 0:
                raise LeakageGuardError(
                    f"{name} split is empty."
                )

            if np.any(stream.t[1:] < stream.t[:-1]):
                raise LeakageGuardError(
                    f"{name} timestamps are not monotonic."
                )

        if train.t.max() >= val.t.min():
            raise LeakageGuardError(
                "Train and validation timestamps overlap."
            )

        if val.t.max() >= test.t.min():
            raise LeakageGuardError(
                "Validation and test timestamps overlap."
            )

    # Invariant 2: Pre-forward timestamp validation
    @staticmethod
    def check_pre_forward_timestamps(
        batch_src: np.ndarray,
        batch_dst: np.ndarray,
        batch_t: np.ndarray,
        node_last_update_t: np.ndarray,
        sampled_neighbor_eids: np.ndarray,
        sampled_neighbor_t: np.ndarray,
        batch_start_eid: int,
    ) -> None:

        if len(batch_t) == 0:
            raise LeakageGuardError("Empty batch.")

        batch_min_t = np.min(batch_t)

        touched_nodes = np.union1d(
            batch_src, batch_dst
        ).astype(np.int64)

        if np.any(
            node_last_update_t[touched_nodes] > batch_min_t
        ):
            raise LeakageGuardError(
                "Node memory contains future information."
            )

        if np.any(
            sampled_neighbor_eids >= batch_start_eid
        ):
            raise LeakageGuardError(
                "Neighbor sampling includes current or future edges."
            )

        if np.any(sampled_neighbor_t > batch_min_t):
            raise LeakageGuardError(
                "Sampled neighbor timestamps contain future events."
            )

    # Invariant 3: Future perturbation invariance
    @staticmethod
    def check_future_perturbation_invariance(
        predict_stream_fn: Callable[[TemporalStream], np.ndarray],
        stream: TemporalStream,
        t_star: int,
        seed: int = 42,
    ) -> None:

        past_mask = stream.t <= t_star
        future_mask = stream.t > t_star

        if not np.any(past_mask) or not np.any(future_mask):
            raise LeakageGuardError(
                "t_star must create non-empty past and future subsets."
            )

        clean_stream = copy.deepcopy(stream)
        corrupted_stream = copy.deepcopy(stream)

        rng = np.random.default_rng(seed)

        # Corrupt only future destination IDs
        all_nodes = np.union1d(stream.src, stream.dst)

        corrupted_stream.dst[future_mask] = rng.choice(
            all_nodes,
            size=int(future_mask.sum()),
            replace=True,
        )

        # Corrupt only future edge features
        corrupted_stream.msg[future_mask] = rng.normal(
            loc=0.0,
            scale=10.0,
            size=corrupted_stream.msg[future_mask].shape,
        ).astype(stream.msg.dtype)

        def reset_seed():
            random.seed(seed)
            np.random.seed(seed)

            try:
                import torch
                torch.manual_seed(seed)
            except ImportError:
                pass

        reset_seed()

        preds_clean = np.asarray(
            predict_stream_fn(clean_stream)
        ).copy()

        reset_seed()

        preds_corrupted = np.asarray(
            predict_stream_fn(corrupted_stream)
        ).copy()

        if (
            preds_clean.ndim == 0
            or preds_corrupted.ndim == 0
            or len(preds_clean) != stream.num_events
            or len(preds_corrupted) != stream.num_events
        ):
            raise LeakageGuardError(
                "Predictor returned an invalid number of predictions."
            )

        if not np.array_equal(
            preds_clean[past_mask],
            preds_corrupted[past_mask],
        ):
            raise LeakageGuardError(
                "Future perturbation changed past predictions."
            )

    # Invariant 4: Shuffled-label collapse
    @staticmethod
    def check_shuffled_label_collapse(
        train_and_score_val_fn: Callable[
            [TemporalStream, TemporalStream, int], float
        ],
        train: TemporalStream,
        val: TemporalStream,
        tolerance_multiplier: float = 3.0,
        seed: int = 42,
    ) -> float:

        if train.num_events == 0 or val.num_events == 0:
            raise LeakageGuardError(
                "Training and validation must be non-empty."
            )

        rng = np.random.default_rng(seed)

        shuffled_train = copy.deepcopy(train)
        shuffled_train.y[:] = rng.permutation(train.y)

        shuffled_ap = float(
            train_and_score_val_fn(
                shuffled_train,
                copy.deepcopy(val),
                seed,
            )
        )

        base_rate = float(np.mean(val.y == 1))

        threshold = max(
            base_rate * tolerance_multiplier,
            base_rate + 0.02,
        )

        if not np.isfinite(shuffled_ap):
            raise LeakageGuardError(
                "Invalid shuffled-label PR-AUC."
            )

        if shuffled_ap > threshold:
            raise LeakageGuardError(
                f"Shuffled-label PR-AUC {shuffled_ap:.6f} "
                f"exceeds threshold {threshold:.6f}."
            )

        return shuffled_ap


# --------------------------------------------------
# Planted Leakage Traps
# --------------------------------------------------

# Trap 1: Random split
def inject_trap_random_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TemporalStream, TemporalStream, TemporalStream]:

    if not (
        0 < val_ratio < 1
        and 0 < test_ratio < 1
        and val_ratio + test_ratio < 1
    ):
        raise ValueError("Invalid split ratios.")

    rng = np.random.default_rng(seed)

    n = stream.num_events
    indices = rng.permutation(n)

    val_start = int(n * (1 - val_ratio - test_ratio))
    test_start = int(n * (1 - test_ratio))

    def make_stream(idx):

        # Sort internally, but preserve random membership
        idx = idx[np.argsort(
            stream.t[idx], kind="stable"
        )]

        return TemporalStream(
            src=stream.src[idx].copy(),
            dst=stream.dst[idx].copy(),
            t=stream.t[idx].copy(),
            msg=stream.msg[idx].copy(),
            y=stream.y[idx].copy(),
        )

    train = make_stream(indices[:val_start])

    val = make_stream(
        indices[val_start:test_start]
    )

    test = make_stream(indices[test_start:])

    return train, val, test


# Trap 2: Update state before prediction
def inject_trap_pre_update_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:

    n = len(t)

    features = np.zeros(
        (n, 8), dtype=np.float32
    )

    event_count = defaultdict(int)
    anomaly_count = defaultdict(int)
    pair_count = defaultdict(int)

    for i in range(n):

        u = int(src[i])
        v = int(dst[i])
        label = int(y[i])

        # Intentionally incorrect:
        # update state BEFORE extracting features
        for node in {u, v}:
            event_count[node] += 1
            anomaly_count[node] += label

        pair_count[(u, v)] += 1

        features[i] = [
            event_count[u],
            event_count[v],
            anomaly_count[u],
            anomaly_count[v],
            anomaly_count[u] / event_count[u],
            anomaly_count[v] / event_count[v],
            pair_count[(u, v)],
            anomaly_count[u] + anomaly_count[v],
        ]

    return features


# Trap 3: Full-timeline graph statistics
def inject_trap_full_timeline_stats(
    stream: TemporalStream,
) -> np.ndarray:

    n = stream.num_events

    if n == 0:
        return np.empty((0, 8), dtype=np.float32)

    num_nodes = int(
        max(stream.src.max(), stream.dst.max())
    ) + 1

    # Intentionally incorrect:
    # calculate graph statistics using ALL events
    out_degree = np.bincount(
        stream.src,
        minlength=num_nodes,
    )

    in_degree = np.bincount(
        stream.dst,
        minlength=num_nodes,
    )

    total_degree = out_degree + in_degree

    anomaly_out = np.bincount(
        stream.src,
        weights=stream.y,
        minlength=num_nodes,
    )

    anomaly_in = np.bincount(
        stream.dst,
        weights=stream.y,
        minlength=num_nodes,
    )

    anomaly_rate = (
        (anomaly_out + anomaly_in)
        / np.maximum(total_degree, 1)
    )

    u = stream.src
    v = stream.dst

    features = np.column_stack([
        out_degree[u],
        in_degree[u],
        total_degree[u],
        out_degree[v],
        in_degree[v],
        total_degree[v],
        anomaly_rate[u],
        anomaly_rate[v],
    ]).astype(np.float32)

    return features
