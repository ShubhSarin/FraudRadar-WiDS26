
"""Strictly causal rolling graph features for FraudRadar."""

from __future__ import annotations

from collections import defaultdict, deque
from math import log1p, sqrt

import numpy as np


WINDOWS = (3600, 86400, 604800)


class NodeHistory:
    """Maintain causal interaction history for one node."""

    __slots__ = (
        "windows",
        "last_seen",
        "gap_count",
        "gap_sum",
        "gap_sq_sum",
    )

    def __init__(self):
        self.windows = [deque() for _ in WINDOWS]
        self.last_seen = None

        self.gap_count = 0
        self.gap_sum = 0.0
        self.gap_sq_sum = 0.0

    def read_features(self, timestamp):

        counts = []

        # Remove expired events from each window
        for window, history in zip(WINDOWS, self.windows):

            cutoff = timestamp - window

            while history and history[0] < cutoff:
                history.popleft()

            counts.append(len(history))

        # Recency and cold-start indicator
        if self.last_seen is None:
            recency = 0.0
            cold_start = 1.0
        else:
            recency = log1p(timestamp - self.last_seen)
            cold_start = 0.0

        count_1h, count_24h, count_7d = counts

        # Short-term activity surge
        surge = count_1h / (count_24h / 24.0 + 1.0)

        # Goh-Barabasi burstiness
        burstiness = 0.0

        if self.gap_count >= 2:

            mean = self.gap_sum / self.gap_count

            variance = max(
                0.0,
                self.gap_sq_sum / self.gap_count
                - mean * mean,
            )

            std = sqrt(variance)

            burstiness = (
                (std - mean)
                / (std + mean + 1e-8)
            )

        return (
            recency,
            cold_start,
            count_1h,
            count_24h,
            count_7d,
            surge,
            burstiness,
        )

    def update(self, timestamp):

        # Update inter-event gap statistics
        if self.last_seen is not None:

            gap = timestamp - self.last_seen

            self.gap_count += 1
            self.gap_sum += gap
            self.gap_sq_sum += gap * gap

        self.last_seen = timestamp

        # Add event to all rolling windows
        for history in self.windows:
            history.append(timestamp)


def extract_causal_rolling_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, list[str]]:

    src = np.asarray(src)
    dst = np.asarray(dst)
    t = np.asarray(t)

    n = len(t)

    if not (len(src) == len(dst) == n):
        raise ValueError(
            "src, dst and t must have equal lengths."
        )

    if np.any(t[1:] < t[:-1]):
        raise ValueError(
            "Timestamps must be monotonic non-decreasing."
        )

    # Define feature columns
    node_feature_names = [
        "log_recency",
        "cold_start",
        "count_1h",
        "count_24h",
        "count_7d",
        "activity_surge",
        "burstiness",
    ]

    feature_names = (
        ["src_" + name for name in node_feature_names]
        + ["dst_" + name for name in node_feature_names]
        + ["pair_repeat_count"]
    )

    features = np.zeros(
        (n, len(feature_names)),
        dtype=np.float32,
    )

    histories = defaultdict(NodeHistory)
    pair_counts = defaultdict(int)

    # Convert NumPy scalars to Python integers once
    sources = src.tolist()
    destinations = dst.tolist()
    timestamps = t.tolist()

    i = 0

    while i < n:

        timestamp = timestamps[i]

        # Identify all events at the same timestamp
        j = i + 1

        while j < n and timestamps[j] == timestamp:
            j += 1

        # Phase 1: Read features using only past history
        feature_cache = {}

        for k in range(i, j):

            u = sources[k]
            v = destinations[k]

            if u not in feature_cache:
                feature_cache[u] = (
                    histories[u].read_features(timestamp)
                )

            if v not in feature_cache:
                feature_cache[v] = (
                    histories[v].read_features(timestamp)
                )

            features[k] = (
                feature_cache[u]
                + feature_cache[v]
                + (pair_counts.get((u, v), 0),)
            )

        # Phase 2: Commit all events at this timestamp
        for k in range(i, j):

            u = sources[k]
            v = destinations[k]

            histories[u].update(timestamp)

            if u != v:
                histories[v].update(timestamp)

            pair_counts[(u, v)] += 1

        i = j

    return features, feature_names
