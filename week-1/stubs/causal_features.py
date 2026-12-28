"""O(E) single-pass strictly causal (< t) rolling graph feature extractor."""

from __future__ import annotations
from collections import defaultdict, deque

import numpy as np

# Elapsed seconds matching JODIEDataset("wikipedia" | "reddit" | "mooc") and D4
WINDOWS_SEC: dict[str, int] = {
    "1h": 3_600,
    "24h": 86_400,
    "7d": 604_800,
}


def extract_causal_rolling_features(
    src: np.ndarray,
    dst: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    E = len(t)

    if len(src) != E or len(dst) != E:
        raise ValueError("src, dst and t must have equal lengths.")

    if not np.all(np.diff(t) >= 0):
        raise ValueError(
            "Timestamps must be monotonically non-decreasing."
        )

    K = 20
    EPS = 1e-8

    out_queues = {
        name: defaultdict(deque)
        for name in WINDOWS_SEC
    }

    in_queues = {
        name: defaultdict(deque)
        for name in WINDOWS_SEC
    }

    last_seen = {}

    interval_queues = defaultdict(deque)

    interval_sums = defaultdict(float)
    interval_sq_sums = defaultdict(float)

    pair_counts = defaultdict(int)

    feature_names = [
        "src_log_recency",
        "dst_log_recency",
        "src_cold_start",
        "dst_cold_start",

        "src_out_1h",
        "dst_in_1h",

        "src_out_24h",
        "dst_in_24h",

        "src_out_7d",
        "dst_in_7d",

        "src_surge",
        "dst_surge",

        "src_burstiness",
        "dst_burstiness",

        "pair_repeat_count",
    ]

    F = len(feature_names)

    features = np.zeros((E, F), dtype=np.float32)

    def get_burstiness(node):

        intervals = interval_queues[node]
        n = len(intervals)

        if n < 2:
            return 0.0

        mean = interval_sums[node] / n

        variance = (
            interval_sq_sums[node] / n
            - mean * mean
        )

        variance = max(0.0, variance)

        sigma = np.sqrt(variance)

        return (sigma - mean) / (sigma + mean + EPS)

    def update_node_history(node, tau):

        if node in last_seen:

            delta = float(tau - last_seen[node])

            q = interval_queues[node]

            if len(q) == K:

                old = q.popleft()

                interval_sums[node] -= old
                interval_sq_sums[node] -= old * old

            q.append(delta)

            interval_sums[node] += delta
            interval_sq_sums[node] += delta * delta

        last_seen[node] = tau

    i = 0

    while i < E:

        tau = t[i]
        j = i + 1

        while j < E and t[j] == tau:
            j += 1

        for k in range(i, j):

            u = src[k]
            v = dst[k]

            if u in last_seen:

                features[k, 0] = np.log1p(
                    float(tau - last_seen[u])
                )

                features[k, 2] = 0.0

            else:

                features[k, 0] = 0.0
                features[k, 2] = 1.0

            if v in last_seen:

                features[k, 1] = np.log1p(
                    float(tau - last_seen[v])
                )

                features[k, 3] = 0.0

            else:

                features[k, 1] = 0.0
                features[k, 3] = 1.0

            for w_idx, (name, W) in enumerate(
                WINDOWS_SEC.items()
            ):

                q_out = out_queues[name][u]
                q_in = in_queues[name][v]

                cutoff = tau - W

                while q_out and q_out[0] < cutoff:
                    q_out.popleft()

                while q_in and q_in[0] < cutoff:
                    q_in.popleft()

                features[k, 4 + 2 * w_idx] = len(q_out)
                features[k, 5 + 2 * w_idx] = len(q_in)


            src_1h = features[k, 4]
            dst_1h = features[k, 5]

            src_24h = features[k, 6]
            dst_24h = features[k, 7]

            features[k, 10] = (
                src_1h / (src_24h / 24.0 + 1.0)
            )

            features[k, 11] = (
                dst_1h / (dst_24h / 24.0 + 1.0)
            )

            features[k, 12] = get_burstiness(u)
            features[k, 13] = get_burstiness(v)

            features[k, 14] = np.log1p(
                pair_counts[(u, v)]
            )

        for k in range(i, j):

            u = src[k]
            v = dst[k]

            for name in WINDOWS_SEC:

                out_queues[name][u].append(tau)
                in_queues[name][v].append(tau)

            update_node_history(u, tau)

            if v != u:
                update_node_history(v, tau)
            pair_counts[(u, v)] += 1
        i = j

    np.nan_to_num(
        features,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return features, feature_names