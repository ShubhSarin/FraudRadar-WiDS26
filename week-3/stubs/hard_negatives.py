"""Week 3 Stub 1: Strictly causal historical & inductive hard-negative sampling."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class HardNegativeConfig:
    """Configuration for Stage 1 self-supervised dynamic link-prediction negatives."""

    hard_neg_ratio: float = 0.5
    recent_pool_size: int = 2_000
    max_history_per_node: int = 100
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= self.hard_neg_ratio <= 1.0):
            raise ValueError("hard_neg_ratio must lie in [0.0, 1.0].")
        if self.recent_pool_size <= 0:
            raise ValueError("recent_pool_size must be > 0.")
        if self.max_history_per_node <= 0:
            raise ValueError("max_history_per_node must be > 0.")


def assert_no_positive_collision(
    src: np.ndarray,
    pos_dst: np.ndarray,
    neg_dst: np.ndarray,
    *,
    allow_self_loops: bool = False,
) -> None:
    """Verify sampled negative destinations do not collide with batch positives (or self-loops)."""
    if not (len(src) == len(pos_dst) == len(neg_dst)):
        raise ValueError("src, pos_dst, and neg_dst must have identical lengths.")

    pos_pairs = {(int(u), int(v)) for u, v in zip(src, pos_dst)}
    for idx, (u, v_neg) in enumerate(zip(src, neg_dst)):
        u_int, v_int = int(u), int(v_neg)
        if not allow_self_loops and u_int == v_int:
            raise ValueError(
                f"Self-loop negative at index {idx}: ({u_int}, {v_int}) is invalid."
            )
        if (u_int, v_int) in pos_pairs:
            raise ValueError(
                f"Hard-negative collision at index {idx}: ({u_int}, {v_int}) "
                "is a positive edge in the current batch."
            )


class CausalHistoryIndex:
    """Strictly causal per-node past destination store for Stage 1 hard-negative sampling.

    Causality rule:
        Call ``sample_negatives(...)`` BEFORE ``update(src, dst)`` for every training batch,
        and call ``reset_state()`` at the start of every pretraining epoch.
    """

    def __init__(
        self,
        dst_min_id: int,
        dst_max_id: int,
        config: HardNegativeConfig | None = None,
    ) -> None:
        if dst_max_id <= dst_min_id:
            raise ValueError("dst_max_id must be strictly greater than dst_min_id.")
        self.dst_min_id = int(dst_min_id)
        self.dst_max_id = int(dst_max_id)
        self.config = config or HardNegativeConfig()
        self._node_history: dict[int, deque[int]] = defaultdict(
            lambda: deque(maxlen=self.config.max_history_per_node)
        )
        self._recent_dsts: deque[int] = deque(maxlen=self.config.recent_pool_size)

    def reset_state(self) -> None:
        """Clear all accumulated destination history at epoch start."""
        self._node_history.clear()
        self._recent_dsts.clear()

    def update(self, src: np.ndarray, dst: np.ndarray) -> None:
        """Record batch interactions strictly AFTER sampling negatives and running forward."""
        for u, v in zip(src, dst):
            u_int, v_int = int(u), int(v)
            self._node_history[u_int].append(v_int)
            self._recent_dsts.append(v_int)

    def get_past_destinations(self, src_id: int) -> tuple[int, ...]:
        """Return strictly prior destinations seen for ``src_id``."""
        return tuple(self._node_history.get(int(src_id), ()))

    def sample_negatives(
        self,
        src: np.ndarray,
        pos_dst: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Sample 1 negative destination per positive edge using a 50/50 hard/random mix.

        Requirements:
        1. For ``hard_neg_ratio`` of batch events, sample from ``src``'s past destinations
           (falling back to ``self._recent_dsts`` for cold-start nodes, then uniform random).
        2. For the remaining events, sample uniformly from ``[dst_min_id, dst_max_id)``.
        3. Never collide with any ``(src[i], pos_dst[i])`` pair in the current batch
           (verify with ``assert_no_positive_collision``).
        """
        raise NotImplementedError(
            "Implement CausalHistoryIndex.sample_negatives following "
            "week-3/NOTES_PRETRAINING_AND_DEFENSES.md."
        )
