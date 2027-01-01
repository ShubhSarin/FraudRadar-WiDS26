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
    n=len(t)
    if len(src) != n or len(dst) != n:
        raise ValueError("src, dst and t must have equal lengths.")
    
    if np.any(np.diff(t) < 0):
        raise ValueError("Timestamps must be sorted.")
    
    feature_names = [
            "src_log_recency",
            "dst_log_recency",
            "src_cold_start",
            "dst_cold_start",
            "src_count_1h",
            "dst_count_1h",
            "src_count_24h",
            "dst_count_24h",
            "src_count_7d",
            "dst_count_7d",
            "src_activity_surge",
            "dst_activity_surge",
            "src_burstiness",
            "dst_burstiness",
            "pair_repeat_count",]
    
    features=np.zeros((n,len(feature_names)),dtype=np.float32)
    if n==0:
        return features, feature_names
    num_nodes=int(max(src.max(),dst.max()))+1
    window_1h = [deque() for _ in range(num_nodes)]
    window_24h = [deque() for _ in range(num_nodes)]
    window_7d = [deque() for _ in range(num_nodes)]

    last_seen = np.zeros(num_nodes, dtype=np.int64)
    has_seen = np.zeros(num_nodes, dtype=bool)
    interval_count = np.zeros(num_nodes, dtype=np.int64)
    interval_sum = np.zeros(num_nodes, dtype=np.float64)
    interval_sq_sum = np.zeros(num_nodes, dtype=np.float64)
    pair_count=defaultdict(int)
    i=0
    while i<n:
    
        tau=int(t[i])
    
        j=i
        while j<n and t[j]==tau:
            j+=1

        for k in range(i, j):
            u = int(src[k])
            v = int(dst[k])

            for node in (u, v):
                while window_1h[node] and window_1h[node][0] < tau - 3600:
                    window_1h[node].popleft()

                while window_24h[node] and window_24h[node][0] < tau - 86400:
                    window_24h[node].popleft()

                while window_7d[node] and window_7d[node][0] < tau - 604800:
                    window_7d[node].popleft()
        for k in range(i, j):
            u=int(src[k])
            v=int(dst[k])
    
            if has_seen[u]:
                features[k, 0]=np.log1p(max(0,tau-last_seen[u]))
            else:
                features[k, 0]=0.0
    
            if has_seen[v]:
                features[k,1]=np.log1p(max(0,tau-last_seen[v]))
            else:
                features[k,1]=0.0
            features[k, 2]=float(not has_seen[u])
            features[k, 3]=float(not has_seen[v])
            counts_u=[len(window_1h[u]),len(window_24h[u]),len(window_7d[u])]
            counts_v=[len(window_1h[v]),len(window_24h[v]),len(window_7d[v])]
    
            features[k, 4]=counts_u[0]
            features[k, 5]=counts_v[0]
            features[k, 6]=counts_u[1]
            features[k, 7]=counts_v[1]
            features[k, 8]=counts_u[2]
            features[k, 9]=counts_v[2]
    
            features[k, 10]=(counts_u[0]/(counts_u[1]/24+1))
            features[k,11]=(counts_v[0]/(counts_v[1]/24.0+1.0))
            for node, col in ((u, 12), (v, 13)):
                count=interval_count[node]
                if count<2:
                    burstiness=0.0
                else:
                    mean=interval_sum[node]/count
                    variance =(interval_sq_sum[node]/count-mean**2)
                    std=np.sqrt(max(0.0,variance))
                    burstiness=((std-mean)/(std+mean+1e-8))
    
                features[k,col]=burstiness
            features[k,14]=pair_count[(u, v)]
        for k in range(i, j):
            u=int(src[k])
            v=int(dst[k])
    
            for node in (u,v):
                if has_seen[node]:
                    delta=tau-last_seen[node]
                    interval_count[node]+=1
                    interval_sum[node]+=delta
                    interval_sq_sum[node]+=delta*delta
    
                last_seen[node]=tau
                has_seen[node]=True
    
                window_1h[node].append(tau)
                window_24h[node].append(tau)
                window_7d[node].append(tau)
    
            pair_count[(u, v)]+=1
        i=j
    features = np.nan_to_num(features,nan=0.0,posinf=0.0,neginf=0.0)
    
    return features, feature_names
    """Compute strictly causal rolling graph statistics in O(E) amortized time.

    Causality & Complexity Contract:
    1. `t` must be monotonic non-decreasing (`np.all(np.diff(t) >= 0)`). Raise `ValueError` if not.
    2. STRICT `< t` CAUSALITY (Two-Phase Timestamp Commit):
       If multiple events share the exact same timestamp `tau` (`t[i] == t[i+1] == tau`),
       NONE of the events at `tau` may see each other's updates! Read features for the entire
       `tau` slice from history `< tau` first, and commit all events at `tau` into your
       per-node `collections.deque` structures ONLY after advancing past `tau`.
    3. AMORTIZED O(E) RUNTIME:
       Maintain sliding `deque` windows per node so each event enters and exits each window
       (`1h`, `24h`, `7d`) at most once. Must process 672k edges in a few seconds on CPU.
    4. Recommended feature set (at least 8 columns, `float32`, zero `NaN` or `inf`):
       - Source & destination log-recency (`log1p(t - last_seen_t)`, plus cold-start indicators)
       - Source & destination causal rolling event counts across `1h`, `24h`, `7d`
       - Short-vs.-long activity surge ratio (`deg_1h / (deg_24h / 24.0 + 1.0)`)
       - Goh-Barabasi inter-event burstiness `B = (sigma - mu) / (sigma + mu + eps)`
       - Prior `(src, dst)` repeat interaction count and/or unique 24h counterparty count

    Returns:
        features: `np.ndarray` of shape `(len(t), F)` with `dtype=np.float32`.
        feature_names: `list[str]` of length `F` naming every column for interpretability.
    """
    
