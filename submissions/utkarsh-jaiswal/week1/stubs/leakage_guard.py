"""Deterministic LeakageGuard invariants and D1 planted leakage trap injectors."""

from __future__ import annotations

from typing import Callable
import numpy as np

from stubs.splits_and_metrics import TemporalStream


class LeakageGuardError(AssertionError):
    """Raised whenever a temporal causality or evaluation invariant is violated."""


class LeakageGuard:
    """Non-negotiable deterministic referee with veto power over every reported score."""

    @staticmethod
    def check_split_monotonicity(
        train: TemporalStream,
        val: TemporalStream,
        test: TemporalStream,
    ) -> None:
        """Invariant #1: Verify internal timestamp monotonicity, non-empty splits, and
        strict cross-split ordering (`train.t.max() < val.t.min()` and `val.t.max() < test.t.min()`).

        Raises:
            LeakageGuardError: On any ordering or overlap violation.
        """
        if len(train.t)==0 or len(val.t)==0 or len(test.t)==0:
            raise LeakageGuardError("One or more splits are empty.")
        if np.any(train.t[1:]<train.t[:-1]):
            raise LeakageGuardError("Train timestamps are not sorted.")
        if np.any(val.t[1:]<val.t[:-1]):
            raise LeakageGuardError("Validation timestamps are not sorted.")
        if np.any(test.t[1:]<test.t[:-1]):
            raise LeakageGuardError("Test timestamps are not sorted.")
        if train.t.max()>=val.t.min():
            raise LeakageGuardError("Train and validation overlap.")
        if val.t.max()>=test.t.min():
            raise LeakageGuardError("Validation and test overlap.")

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
        """Invariant #2: Verify before a batch forward pass that:
        - No touched node in `batch_src` or `batch_dst` has `node_last_update_t > batch_t.min()`.
        - Every sampled neighbor edge ID is strictly `< batch_start_eid` (from a prior batch)
          and has timestamp `<= batch_t.min()`.

        Raises:
            LeakageGuardError: If memory or neighbor history already contains current/future events.
        """

        
        if len(batch_t)==0:
            raise LeakageGuardError("Current batch is empty.")
        current_time=batch_t.min()
        touched_nodes=np.unique(np.concatenate((batch_src, batch_dst)))
        if np.any(touched_nodes < 0) or np.any(touched_nodes>=len(node_last_update_t)):
            raise LeakageGuardError("Invalid node ID.")
        if np.any(node_last_update_t[touched_nodes]>current_time):
            raise LeakageGuardError("Future information found in node memory.")
        if len(sampled_neighbor_eids)!=len(sampled_neighbor_t):
            raise LeakageGuardError("Neighbor arrays have different lengths.")
        if np.any(sampled_neighbor_eids>=batch_start_eid):
            raise LeakageGuardError("Current/future edge sampled.")
        if np.any(sampled_neighbor_t>current_time):
            raise LeakageGuardError("Future neighbor timestamp detected.")

    @staticmethod
    def check_future_perturbation_invariance(
        predict_stream_fn: Callable[[TemporalStream], np.ndarray],
        stream: TemporalStream,
        t_star: int,
        seed: int = 42,
    ) -> None:
        """Invariant #3 (Bit-for-Bit Future-Perturbation Invariance):
        1. Run `predict_stream_fn` on a clean copy of `stream` with fixed `seed`.
        2. Create a corrupted copy of `stream` where EVERY event with `t > t_star` has
           scrambled `dst` node IDs and randomized `msg` features.
        3. Re-run `predict_stream_fn` with the exact same `seed`.
        4. Assert predictions for all events with `t <= t_star` are bit-for-bit identical
           (`np.array_equal(preds_clean[past_mask], preds_corrupted[past_mask])`).

        Raises:
            LeakageGuardError: If any prediction at `t <= t_star` changes by even 1 ULP,
                or if `t_star` does not partition `stream` into non-empty past and future subsets.
        """
        past_mask=stream.t<=t_star
        future_mask=stream.t>t_star
        if not np.any(past_mask) or not np.any(future_mask):
            raise LeakageGuardError(
                "t_star must divide the stream into non-empty past and future.")
        clean_stream=TemporalStream(
            src=stream.src.copy(),
            dst=stream.dst.copy(),
            t=stream.t.copy(),
            msg=stream.msg.copy(),
            y=stream.y.copy())
        np.random.seed(seed)
        preds_clean=np.asarray(predict_stream_fn(clean_stream))
        corrupted_stream=TemporalStream(
            src=stream.src.copy(),
            dst=stream.dst.copy(),
            t=stream.t.copy(),
            msg=stream.msg.copy(),
            y=stream.y.copy())

        rng = np.random.default_rng(seed)
        num_nodes = int(max(stream.src.max(), stream.dst.max()))+1
        corrupted_dst = rng.integers(
            0, num_nodes, size=np.sum(future_mask))
        same_nodes=corrupted_dst==corrupted_stream.src[future_mask]
        corrupted_dst[same_nodes]=(
            corrupted_dst[same_nodes]+1)%num_nodes

        corrupted_stream.dst[future_mask]=corrupted_dst
        corrupted_stream.msg[future_mask]=rng.normal(
            size=corrupted_stream.msg[future_mask].shape
        ).astype(corrupted_stream.msg.dtype)

        np.random.seed(seed)
        preds_corrupted=np.asarray(
            predict_stream_fn(corrupted_stream))
        if (
            preds_clean.shape[0]!=len(stream.t)
            or preds_corrupted.shape[0]!=len(stream.t)):
            raise LeakageGuardError("Prediction count does not match the number of events.")
        if not np.array_equal(
            preds_clean[past_mask],
            preds_corrupted[past_mask]):
            raise LeakageGuardError("Future information has affected past predictions!")

    @staticmethod
    def check_shuffled_label_collapse(
        train_and_score_val_fn: Callable[[TemporalStream, TemporalStream, int], float],
        train: TemporalStream,
        val: TemporalStream,
        tolerance_multiplier: float = 3.0,
        seed: int = 42,
    ) -> float:
        """Invariant #4: Permute `train.y` randomly, train via `train_and_score_val_fn`,
        and verify validation `PR-AUC` collapses near the validation positive base rate
        (`<= max(base_rate * tolerance_multiplier, base_rate + 0.02)`).

        Returns:
            The shuffled-label validation `PR-AUC`.

        Raises:
            LeakageGuardError: If validation `PR-AUC` remains suspiciously elevated under random labels.
        """
        rng=np.random.default_rng(seed)
        shuffled_train=TemporalStream(
            src=train.src.copy(),
            dst=train.dst.copy(),
            t=train.t.copy(),
            msg=train.msg.copy(),
            y=train.y.copy())
        rng.shuffle(shuffled_train.y)
        shuffled_pr_auc = train_and_score_val_fn(
            shuffled_train, val, seed)
        base_rate=np.mean(val.y)
        threshold=max(
            base_rate*tolerance_multiplier,
            base_rate+0.02)
        if shuffled_pr_auc>threshold:
            raise LeakageGuardError(
                f"Shuffled-label PR-AUC ({shuffled_pr_auc:.4f}) "
                f"is suspiciously high. Maximum allowed: {threshold:.4f}")

        return float(shuffled_pr_auc)


# ---------------------------------------------------------------------------
# Planted Leakage Traps on D1 (Used to quantify `inflation` and test the Guard)
# ---------------------------------------------------------------------------


def inject_trap_random_split(
    stream: TemporalStream,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TemporalStream, TemporalStream, TemporalStream]:
    """Planted Trap #1: Split `stream` randomly (shuffling across time) instead of chronologically."""
    if val_ratio<=0 or test_ratio<=0:
        raise ValueError("Validation and test ratios must be positive.")
    if val_ratio+test_ratio>=1:
        raise ValueError("Validation and test ratios must sum to less than 1.")
    n=len(stream.t)
    if n<3:
        raise ValueError("Stream must contain at least 3 events.")

    rng=np.random.default_rng(seed)
    indices=rng.permutation(n)

    test_size = int(n*test_ratio)
    val_size = int(n*val_ratio)
    train_size=n-val_size-test_size
    train_idx=indices[:train_size]
    val_idx=indices[train_size:train_size+val_size]
    test_idx =indices[train_size+val_size:]
    def make_split(idx):
        return TemporalStream(
            src=stream.src[idx].copy(),
            dst=stream.dst[idx].copy(),
            t=stream.t[idx].copy(),
            msg=stream.msg[idx].copy(),
            y=stream.y[idx].copy())

    return (
        make_split(train_idx),
        make_split(val_idx),
        make_split(test_idx))


def inject_trap_pre_update_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Planted Trap #2: Simulate pre-predict state update by updating node event/anomaly counters
    BEFORE reading features for the current interaction (leaking current batch/event state!).
    """
    num_nodes=int(max(src.max(),dst.max()))+1
    node_event_count=np.zeros(num_nodes,dtype=np.float64)
    node_fraud_count=np.zeros(num_nodes,dtype=np.float64)
    features=np.zeros((len(src),4),dtype=np.float64)
    for i in range(len(src)):
        u=int(src[i])
        v=int(dst[i])
        node_event_count[u]+=1
        node_event_count[v]+=1
        node_fraud_count[u]+=y[i]
        node_fraud_count[v]+=y[i]
        features[i,0]=node_event_count[u]
        features[i,1]=node_event_count[v]
        features[i,2]=node_fraud_count[u]
        features[i,3]=node_fraud_count[v]

    return features


def inject_trap_full_timeline_stats(stream: TemporalStream) -> np.ndarray:
    """Planted Trap #3: Compute node degrees, hub scores/PageRank, or historical rates across
    100% of `stream` (train + val + test combined) instead of strictly causal windows.
    """
    num_nodes = int(max(stream.src.max(),stream.dst.max()))+1
    degree = np.zeros(num_nodes, dtype=np.float64)

    for i in range(stream.num_events):
        u=int(stream.src[i])
        v=int(stream.dst[i])
        degree[u]+=1
        degree[v]+=1

    features = np.zeros((stream.num_events,4),dtype=np.float64)
    for i in range(stream.num_events):
        u=int(stream.src[i])
        v=int(stream.dst[i])
        features[i,0]=degree[u]
        features[i,1]=degree[v]
        features[i,2]=degree[u]/stream.num_events
        features[i,3]=degree[v]/stream.num_events

    return features
