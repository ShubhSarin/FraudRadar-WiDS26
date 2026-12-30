"""Week 3 Stub 3: Camouflage defenses (neighbor pruning & dual-timescale memory drift)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np


@dataclass(frozen=True)
class DefenseConfig:
    """Hyperparameters for Config F (Hybrid TGN + Camouflage Defenses)."""

    prune_ratio: float = 0.3
    beta_short: float = 0.5
    beta_long: float = 0.05
    use_causal_rolling_stats: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.prune_ratio < 1.0):
            raise ValueError("prune_ratio must be in [0.0, 1.0).")
        if not (0.0 < self.beta_long < self.beta_short <= 1.0):
            raise ValueError("Require 0 < beta_long < beta_short <= 1.")


def prune_neighbors_by_similarity(
    query_emb: np.ndarray,
    neighbor_embs: np.ndarray,
    prune_ratio: float = 0.3,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return indices of surviving neighbors after dropping the bottom-q% dissimilar ones.

    Always retains at least 1 neighbor whenever ``len(neighbor_embs) >= 1`` so active
    nodes never collapse into isolated zero-message states.
    """
    if not (0.0 <= prune_ratio < 1.0):
        raise ValueError("prune_ratio must be in [0.0, 1.0).")

    q = np.asarray(query_emb, dtype=np.float64)
    nbrs = np.asarray(neighbor_embs, dtype=np.float64)
    if q.ndim != 1:
        raise ValueError("query_emb must have shape (D,).")
    if nbrs.ndim != 2 or nbrs.shape[1] != q.shape[0]:
        raise ValueError("neighbor_embs must have shape (K, D) matching query_emb.")
    k_total = nbrs.shape[0]
    if k_total == 0:
        return np.empty(0, dtype=np.int64)

    k_keep = max(1, int(math.ceil(k_total * (1.0 - prune_ratio))))
    q_norm = float(np.linalg.norm(q))
    nbr_norms = np.linalg.norm(nbrs, axis=1)
    sims = (nbrs @ q) / (nbr_norms * q_norm + eps)

    order = np.argsort(-sims, kind="stable")
    return order[:k_keep].astype(np.int64)


class DualTimescaleMemoryTracker:
    """Strictly causal fast/slow EMA memory tracker to detect sleeper-cell regime shifts.

    Causality rule:
        Call ``compute_drift(node_ids)`` BEFORE predicting, and ``update(node_ids, states)``
        strictly AFTER the forward pass (alongside ``memory.update_state``).
    """

    def __init__(
        self,
        num_nodes: int,
        dim: int,
        *,
        beta_short: float = 0.5,
        beta_long: float = 0.05,
    ) -> None:
        if not (0.0 < beta_long < beta_short <= 1.0):
            raise ValueError("Require 0 < beta_long < beta_short <= 1.")
        self.num_nodes = int(num_nodes)
        self.dim = int(dim)
        self.beta_short = float(beta_short)
        self.beta_long = float(beta_long)
        self.short_ema = np.zeros((self.num_nodes, self.dim), dtype=np.float32)
        self.long_ema = np.zeros((self.num_nodes, self.dim), dtype=np.float32)
        self.initialized = np.zeros(self.num_nodes, dtype=bool)

    def reset_state(self) -> None:
        """Reset all EMA buffers at the start of each epoch."""
        self.short_ema.fill(0.0)
        self.long_ema.fill(0.0)
        self.initialized.fill(False)

    def snapshot(self) -> dict[str, np.ndarray]:
        """Deep-copy EMA state before validation so val updates never bleed into Epoch e+1."""
        return {
            "short_ema": self.short_ema.copy(),
            "long_ema": self.long_ema.copy(),
            "initialized": self.initialized.copy(),
        }

    def restore(self, snap: dict[str, np.ndarray]) -> None:
        """Restore EMA state from a snapshot created by ``snapshot()``."""
        self.short_ema[...] = snap["short_ema"]
        self.long_ema[...] = snap["long_ema"]
        self.initialized[...] = snap["initialized"]

    def compute_drift(
        self,
        node_ids: np.ndarray,
        eps: float = 1e-12,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return strictly causal (l2_drift, cosine_drift) arrays of shape ``(len(node_ids),)``."""
        ids = np.asarray(node_ids, dtype=np.int64)
        s = self.short_ema[ids].astype(np.float64)
        l = self.long_ema[ids].astype(np.float64)
        init = self.initialized[ids]

        l2_drift = np.linalg.norm(s - l, axis=1)
        s_norm = np.linalg.norm(s, axis=1)
        l_norm = np.linalg.norm(l, axis=1)
        both_nonzero = init & (s_norm > eps) & (l_norm > eps)
        cos_sim = np.sum(s * l, axis=1) / np.where(both_nonzero, s_norm * l_norm, 1.0)
        cos_drift = np.where(both_nonzero, np.clip(1.0 - cos_sim, 0.0, 2.0), 0.0)

        l2_drift = np.where(init, l2_drift, 0.0).astype(np.float32)
        return l2_drift, cos_drift.astype(np.float32)

    def update(self, node_ids: np.ndarray, states: np.ndarray) -> None:
        """Update short and long EMAs strictly AFTER forward pass."""
        ids = np.asarray(node_ids, dtype=np.int64)
        vals = np.asarray(states, dtype=np.float32)
        if len(ids) != len(vals):
            raise ValueError("node_ids and states must have matching length.")

        for nid, vec in zip(ids, vals):
            if not self.initialized[nid]:
                self.short_ema[nid] = vec
                self.long_ema[nid] = vec
                self.initialized[nid] = True
            else:
                self.short_ema[nid] = (
                    (1.0 - self.beta_short) * self.short_ema[nid]
                    + self.beta_short * vec
                )
                self.long_ema[nid] = (
                    (1.0 - self.beta_long) * self.long_ema[nid]
                    + self.beta_long * vec
                )


def build_hybrid_tgn_components(
    pretrained_components: dict[str, Any],
    causal_feat_dim: int,
    defense_config: DefenseConfig | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Wrap Stage 1 pretrained TGN with neighbor pruning, memory-drift, and causal feature fusion.

    Expected behavior:
    - Injects similarity/attention-gated neighbor pruning before/inside ``TransformerConv``.
    - Attaches ``DualTimescaleMemoryTracker`` updated post-forward.
    - Expands ``AnomalyHead`` input to fuse ``[z_src, z_dst, msg, time_decay, drift, causal_stats]``.
    """
    raise NotImplementedError(
        "Implement build_hybrid_tgn_components for Config F following "
        "week-3/NOTES_PRETRAINING_AND_DEFENSES.md."
    )
