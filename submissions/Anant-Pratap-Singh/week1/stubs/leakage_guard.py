"""Deterministic LeakageGuard invariants and D1 planted leakage trap injectors."""

from __future__ import annotations

from typing import Callable
import random
import numpy as np

from stubs.splits_and_metrics import TemporalStream


class LeakageGuardError(AssertionError):
    """Raised whenever a temporal causality or evaluation invariant is violated."""

def _copy_stream(
    stream: TemporalStream,
    *,
    src: np.ndarray | None = None,
    dst: np.ndarray | None = None,
    t: np.ndarray | None = None,
    msg: np.ndarray | None = None,
    y: np.ndarray | None = None,
) -> TemporalStream:
    return TemporalStream(
        src=np.array(stream.src if src is None else src, copy=True),
        dst=np.array(stream.dst if dst is None else dst, copy=True),
        t=np.array(stream.t if t is None else t, copy=True),
        msg=np.array(stream.msg if msg is None else msg, copy=True),
        y=np.array(stream.y if y is None else y, copy=True),
    )


def _validate_stream(stream: TemporalStream, name: str) -> None:
    arrays = {
        "src": stream.src,
        "dst": stream.dst,
        "t": stream.t,
        "y": stream.y,
    }

    lengths = {key: len(value) for key, value in arrays.items()}

    if len(set(lengths.values())) != 1:
        raise LeakageGuardError(
            f"{name}: Misaligned arrays: {lengths}"
        )

    if stream.msg.ndim != 2:
        raise LeakageGuardError(
            f"{name}: msg must be a 2D array, got shape {stream.msg.shape}."
        )

    if stream.msg.shape[0] != len(stream.src):
        raise LeakageGuardError(
            f"{name}: msg and event arrays have different lengths."
        )

    if len(stream.t) == 0:
        raise LeakageGuardError(f"{name}: Stream is empty.")

    if not np.issubdtype(stream.t.dtype, np.integer):
        raise LeakageGuardError(
            f"{name}: Timestamps must have an integer dtype."
        )

    if np.any(np.diff(stream.t) < 0):
        raise LeakageGuardError(
            f"{name}: Timestamps are not monotonically non-decreasing."
        )


def _event_fingerprints(stream: TemporalStream) -> set[bytes]:

    fingerprints = set()

    for i in range(len(stream.src)):
        fingerprint = (
            np.asarray(stream.src[i]).tobytes()
            + np.asarray(stream.dst[i]).tobytes()
            + np.asarray(stream.t[i]).tobytes()
            + np.asarray(stream.y[i]).tobytes()
            + np.ascontiguousarray(stream.msg[i]).tobytes()
        )

        fingerprints.add(fingerprint)

    return fingerprints

class LeakageGuard:
    """Non-negotiable deterministic referee with veto power over every reported score."""

    @staticmethod
    def check_split_monotonicity(
        train: TemporalStream,
        val: TemporalStream,
        test: TemporalStream,
    ) -> None:
        _validate_stream(train, "Train")
        _validate_stream(val, "Validation")
        _validate_stream(test, "Test")

        train_max = int(train.t.max())
        val_min = int(val.t.min())
        val_max = int(val.t.max())
        test_min = int(test.t.min())

        if train_max >= val_min:
            raise LeakageGuardError(
                f"Train/validation temporal leakage: "
                f"max(train.t)={train_max} must be strictly "
                f"less than min(val.t)={val_min}."
            )

        if val_max >= test_min:
            raise LeakageGuardError(
                f"Validation/test temporal leakage: "
                f"max(val.t)={val_max} must be strictly "
                f"less than min(test.t)={test_min}."
            )

        train_eids = getattr(train, "eid", None)
        val_eids = getattr(val, "eid", None)
        test_eids = getattr(test, "eid", None)

        if train_eids is not None and val_eids is not None:
            if np.intersect1d(train_eids, val_eids).size:
                raise LeakageGuardError(
                    "Train and validation contain overlapping edge IDs."
                )

        if val_eids is not None and test_eids is not None:
            if np.intersect1d(val_eids, test_eids).size:
                raise LeakageGuardError(
                    "Validation and test contain overlapping edge IDs."
                )
        if train_eids is None or val_eids is None:
            train_events = _event_fingerprints(train)
            val_events = _event_fingerprints(val)

            if train_events.intersection(val_events):
                raise LeakageGuardError(
                    "Train and validation contain identical event records."
                )

        if val_eids is None or test_eids is None:
            val_events = _event_fingerprints(val)
            test_events = _event_fingerprints(test)

            if val_events.intersection(test_events):
                raise LeakageGuardError(
                    "Validation and test contain identical event records."
                )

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
        batch_src = np.asarray(batch_src)
        batch_dst = np.asarray(batch_dst)
        batch_t = np.asarray(batch_t)
        node_last_update_t = np.asarray(node_last_update_t)
        sampled_neighbor_eids = np.asarray(sampled_neighbor_eids)
        sampled_neighbor_t = np.asarray(sampled_neighbor_t)

        if batch_t.ndim != 1 or len(batch_t) == 0:
            raise LeakageGuardError(
                "Current batch must contain at least one timestamp."
            )

        if batch_src.ndim != 1 or batch_dst.ndim != 1:
            raise LeakageGuardError(
                "batch_src and batch_dst must be 1D arrays."
            )

        if len(batch_src) != len(batch_t) or len(batch_dst) != len(batch_t):
            raise LeakageGuardError(
                "Batch source, destination and timestamp arrays are misaligned."
            )

        if not np.issubdtype(batch_t.dtype, np.integer):
            raise LeakageGuardError(
                "Batch timestamps must have an integer dtype."
            )

        if node_last_update_t.ndim != 1:
            raise LeakageGuardError(
                "node_last_update_t must be a 1D array."
            )

        if sampled_neighbor_eids.ndim != 1 or sampled_neighbor_t.ndim != 1:
            raise LeakageGuardError(
                "Sampled neighbor IDs and timestamps must be 1D arrays."
            )

        if len(sampled_neighbor_eids) != len(sampled_neighbor_t):
            raise LeakageGuardError(
                "Sampled neighbor IDs and timestamps are misaligned."
            )

        if not np.issubdtype(sampled_neighbor_eids.dtype, np.integer):
            raise LeakageGuardError(
                "Sampled neighbor edge IDs must be integers."
            )

        if not np.issubdtype(sampled_neighbor_t.dtype, np.integer):
            raise LeakageGuardError(
                "Sampled neighbor timestamps must be integers."
            )

        if not isinstance(batch_start_eid, (int, np.integer)):
            raise LeakageGuardError(
                "batch_start_eid must be an integer."
            )

        if batch_start_eid < 0:
            raise LeakageGuardError(
                "batch_start_eid cannot be negative."
            )

        t_min = batch_t.min()

        touched_nodes = np.unique(
            np.concatenate((batch_src, batch_dst))
        )

        if len(touched_nodes) > 0:
            if (
                np.any(touched_nodes < 0)
                or np.any(touched_nodes >= len(node_last_update_t))
            ):
                raise LeakageGuardError(
                    "A touched node ID is outside node_last_update_t."
                )

            memory_timestamps = node_last_update_t[touched_nodes]

            if np.any(memory_timestamps > t_min):
                bad_nodes = touched_nodes[
                    memory_timestamps > t_min
                ]

                raise LeakageGuardError(
                    f"Node memory contains future information. "
                    f"Current batch minimum timestamp={t_min}; "
                    f"offending nodes={bad_nodes[:10].tolist()}."
                )

        if np.any(sampled_neighbor_eids >= batch_start_eid):
            bad_eids = sampled_neighbor_eids[
                sampled_neighbor_eids >= batch_start_eid
            ]

            raise LeakageGuardError(
                f"Sampled neighbor edges include current/future edges. "
                f"batch_start_eid={batch_start_eid}; "
                f"offending eids={bad_eids[:10].tolist()}."
            )

        if np.any(sampled_neighbor_t > t_min):
            bad_times = sampled_neighbor_t[
                sampled_neighbor_t > t_min
            ]

            raise LeakageGuardError(
                f"Sampled neighbors contain future timestamps. "
                f"Current batch minimum timestamp={t_min}; "
                f"offending timestamps={bad_times[:10].tolist()}."
            )

    @staticmethod
    def check_future_perturbation_invariance(
        predict_stream_fn: Callable[[TemporalStream], np.ndarray],
        stream: TemporalStream,
        t_star: int,
        seed: int = 42,
    ) -> None:
        _validate_stream(stream, "Future-perturbation input")

        past_mask = stream.t <= t_star
        future_mask = stream.t > t_star

        if not np.any(past_mask):
            raise LeakageGuardError(
                "t_star leaves the past subset empty."
            )

        if not np.any(future_mask):
            raise LeakageGuardError(
                "t_star leaves the future subset empty."
            )

        clean_stream = _copy_stream(stream)

        corrupted_src = stream.src.copy()
        corrupted_dst = stream.dst.copy()
        corrupted_t = stream.t.copy()
        corrupted_msg = stream.msg.copy()
        corrupted_y = stream.y.copy()

        rng = np.random.default_rng(seed)

        max_node_id = int(
            max(stream.src.max(), stream.dst.max())
        )

        corrupted_dst[future_mask] = rng.integers(
            low=0,
            high=max_node_id + 1,
            size=int(future_mask.sum()),
            dtype=stream.dst.dtype,
        )

        corrupted_msg[future_mask] = rng.standard_normal(
            size=corrupted_msg[future_mask].shape
        ).astype(corrupted_msg.dtype)

        corrupted_stream = _copy_stream(
            stream,
            src=corrupted_src,
            dst=corrupted_dst,
            t=corrupted_t,
            msg=corrupted_msg,
            y=corrupted_y,
        )

        np_state = np.random.get_state()
        python_state = random.getstate()

        try:
            np.random.seed(seed)
            random.seed(seed)

            preds_clean = np.asarray(
                predict_stream_fn(clean_stream)
            )

            np.random.seed(seed)
            random.seed(seed)

            preds_corrupted = np.asarray(
                predict_stream_fn(corrupted_stream)
            )

        except Exception as exc:
            raise LeakageGuardError(
                f"Prediction function failed during future-perturbation "
                f"testing: {exc}"
            ) from exc

        finally:
            np.random.set_state(np_state)
            random.setstate(python_state)

        if preds_clean.shape != (len(stream.t),):
            raise LeakageGuardError(
                f"Clean predictions must have shape ({len(stream.t)},), "
                f"got {preds_clean.shape}."
            )

        if preds_corrupted.shape != (len(stream.t),):
            raise LeakageGuardError(
                f"Corrupted predictions must have shape ({len(stream.t)},), "
                f"got {preds_corrupted.shape}."
            )

        clean_past = preds_clean[past_mask]
        corrupted_past = preds_corrupted[past_mask]

        if not np.array_equal(clean_past, corrupted_past):
            if (
                np.issubdtype(clean_past.dtype, np.number)
                and np.issubdtype(corrupted_past.dtype, np.number)
            ):
                max_diff = np.max(
                    np.abs(
                        clean_past.astype(np.float64)
                        - corrupted_past.astype(np.float64)
                    )
                )
            else:
                max_diff = float("inf")

            raise LeakageGuardError(
                f"Future-perturbation invariance FAILED. "
                f"Past predictions changed after corrupting future events. "
                f"Maximum absolute difference={max_diff}."
            )

    @staticmethod
    def check_shuffled_label_collapse(
        train_and_score_val_fn: Callable[[TemporalStream, TemporalStream, int], float],
        train: TemporalStream,
        val: TemporalStream,
        tolerance_multiplier: float = 3.0,
        seed: int = 42,
    ) -> float:
        _validate_stream(train, "Shuffled-label training")
        _validate_stream(val, "Shuffled-label validation")

        if tolerance_multiplier <= 0:
            raise LeakageGuardError(
                "tolerance_multiplier must be positive."
            )

        base_rate = float(np.mean(val.y))

        if not 0.0 <= base_rate <= 1.0:
            raise LeakageGuardError(
                "Validation labels must be binary."
            )

        if not np.all(np.isin(train.y, [0, 1])):
            raise LeakageGuardError(
                "Training labels must be binary."
            )

        if not np.all(np.isin(val.y, [0, 1])):
            raise LeakageGuardError(
                "Validation labels must be binary."
            )

        rng = np.random.default_rng(seed)

        shuffled_y = train.y.copy()
        shuffled_y = shuffled_y[rng.permutation(len(shuffled_y))]

        shuffled_train = _copy_stream(
            train,
            y=shuffled_y,
        )

        try:
            shuffled_pr_auc = float(
                train_and_score_val_fn(
                    shuffled_train,
                    _copy_stream(val),
                    seed,
                )
            )

        except Exception as exc:
            raise LeakageGuardError(
                f"Shuffled-label training/evaluation failed: {exc}"
            ) from exc

        if not np.isfinite(shuffled_pr_auc):
            raise LeakageGuardError(
                f"Shuffled-label PR-AUC is not finite: {shuffled_pr_auc}."
            )

        if not 0.0 <= shuffled_pr_auc <= 1.0:
            raise LeakageGuardError(
                f"Invalid PR-AUC value: {shuffled_pr_auc}."
            )

        threshold = max(
            base_rate * tolerance_multiplier,
            base_rate + 0.02,
        )

        if shuffled_pr_auc > threshold:
            raise LeakageGuardError(
                f"Shuffled-label null collapse FAILED. "
                f"Validation PR-AUC={shuffled_pr_auc:.6f}, "
                f"positive base rate={base_rate:.6f}, "
                f"maximum allowed={threshold:.6f}."
            )

        return shuffled_pr_auc


# ---------------------------------------------------------------------------
# Planted Leakage Traps on D1 (Used to quantify `inflation` and test the Guard)
# ---------------------------------------------------------------------------


def inject_trap_random_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TemporalStream, TemporalStream, TemporalStream]:
    _validate_stream(stream, "Random-split input")

    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")

    if val_ratio + test_ratio >= 1.0:
        raise ValueError(
            "val_ratio + test_ratio must be less than 1."
        )

    n = len(stream.src)

    if n < 3:
        raise ValueError(
            "At least three events are required for random splitting."
        )

    rng = np.random.default_rng(seed)

    permutation = rng.permutation(n)

    n_val = max(1, int(n * val_ratio))
    n_test = max(1, int(n * test_ratio))
    n_train = n - n_val - n_test

    if n_train < 1:
        raise ValueError(
            "Split ratios leave no training events."
        )

    train_idx = permutation[:n_train]
    val_idx = permutation[n_train:n_train + n_val]
    test_idx = permutation[n_train + n_val:]
    def make_split(indices: np.ndarray) -> TemporalStream:
        return TemporalStream(
            src=stream.src[indices].copy(),
            dst=stream.dst[indices].copy(),
            t=stream.t[indices].copy(),
            msg=stream.msg[indices].copy(),
            y=stream.y[indices].copy(),
        )

    return (
        make_split(train_idx),
        make_split(val_idx),
        make_split(test_idx),
    )

def inject_trap_pre_update_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    src = np.asarray(src)
    dst = np.asarray(dst)
    t = np.asarray(t)
    y = np.asarray(y)

    if not (
        src.ndim == dst.ndim == t.ndim == y.ndim == 1
    ):
        raise ValueError(
            "src, dst, t and y must all be 1D arrays."
        )

    n = len(src)

    if not (len(dst) == len(t) == len(y) == n):
        raise ValueError(
            "src, dst, t and y must have identical lengths."
        )

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y must contain binary labels.")

    if n == 0:
        return np.empty((0, 4), dtype=np.float32)

    if np.any(src < 0) or np.any(dst < 0):
        raise ValueError("Node IDs cannot be negative.")

    if np.any(np.diff(t) < 0):
        raise ValueError(
            "Input timestamps must be non-decreasing."
        )

    num_nodes = int(max(src.max(), dst.max())) + 1

    event_count = np.zeros(num_nodes, dtype=np.int64)
    fraud_count = np.zeros(num_nodes, dtype=np.int64)

    features = np.zeros((n, 4), dtype=np.float32)

    for i in range(n):
        s = int(src[i])
        d = int(dst[i])
        label = int(y[i])

        event_count[s] += 1
        event_count[d] += 1

        fraud_count[s] += label
        fraud_count[d] += label

        features[i, 0] = event_count[s]
        features[i, 1] = event_count[d]
        features[i, 2] = fraud_count[s]
        features[i, 3] = fraud_count[d]

    return features


def inject_trap_full_timeline_stats(stream: TemporalStream) -> np.ndarray:
    _validate_stream(stream, "Full-timeline statistics input")

    src = np.asarray(stream.src, dtype=np.int64)
    dst = np.asarray(stream.dst, dtype=np.int64)

    n = len(src)

    num_nodes = int(max(src.max(), dst.max())) + 1

    global_out_degree = np.bincount(
        src,
        minlength=num_nodes,
    )

    global_in_degree = np.bincount(
        dst,
        minlength=num_nodes,
    )

    features = np.zeros((n, 4), dtype=np.float32)

    features[:, 0] = global_out_degree[src]
    features[:, 1] = global_in_degree[dst]
    features[:, 2] = global_in_degree[src]
    features[:, 3] = global_out_degree[dst]

    return features
