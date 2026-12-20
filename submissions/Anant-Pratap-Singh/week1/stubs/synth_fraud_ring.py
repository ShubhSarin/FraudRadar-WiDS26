
"""D4 Generator: Synthetic Continuous-Time Payment Fraud Ring Stream."""

from __future__ import annotations

from typing import Any
import numpy as np

from stubs.splits_and_metrics import TemporalStream


def generate_synthetic_fraud_ctdg(
    num_accounts: int = 5_000,
    num_edges: int = 150_000,
    fraud_rate: float = 0.01,
    horizon_seconds: int = 30 * 86_400,
    edge_dim: int = 16,
    seed: int = 42,
) -> tuple[TemporalStream, dict[str, Any]]:

    rng = np.random.default_rng(seed)
    if num_accounts < 2:
        raise ValueError("num_accounts must be at least 2.")
    if num_edges <= 0:
        raise ValueError("num_edges must be positive.")
    if not 0 <= fraud_rate <= 1:
        raise ValueError("fraud_rate must be between 0 and 1.")
    if edge_dim != 16:
        raise ValueError("edge_dim must be exactly 16.")
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive.")
    shift_timestamp = horizon_seconds // 2
    n_fraud = round(num_edges * fraud_rate)
    n_benign = num_edges - n_fraud
    if n_fraud > 0:
        if num_accounts < 10:
            raise ValueError("At least 10 accounts are required to generate a ring with 8 mules.")
        if n_fraud < 8 or n_fraud % 2 != 0:
            raise ValueError("Fraud edge count must be even and at least 8 to form complete rings.")
        if horizon_seconds < 60:
            raise ValueError("horizon_seconds must be at least 60 when generating fraud rings.")

    activity = rng.lognormal(mean=0.0,sigma=1.5,size=num_accounts)
    weights = activity / activity.sum()
    benign_src = rng.choice(num_accounts,size=n_benign,p=weights)
    benign_dst = rng.choice(num_accounts,size=n_benign,p=weights)

    if n_benign >= num_accounts:
        benign_src[:num_accounts] = np.arange(num_accounts)
    same = benign_src == benign_dst

    while np.any(same):
        benign_dst[same] = rng.choice(num_accounts,size=same.sum(),p=weights)
        same = benign_src == benign_dst

    benign_t = np.empty(n_benign,dtype=np.int64)
    filled = 0
    while filled < n_benign:
        batch_size = max(1024,2 * (n_benign - filled))
        candidates = rng.integers(0,horizon_seconds + 1,size=batch_size)
        activity_rate = 1 + 0.5 * np.sin(2 * np.pi * candidates / 86400)
        accept = rng.random(batch_size) < (activity_rate / 1.5)
        accepted = candidates[accept]
        take = min(len(accepted),n_benign - filled)
        benign_t[filled:filled + take] = accepted[:take]
        filled += take

    fraud_src = []
    fraud_dst = []
    fraud_t = []
    fraud_ring_ids = []

    recurring_accounts = rng.choice(num_accounts,size=min(50, num_accounts),replace=False)
    all_accounts = np.arange(num_accounts)
    def choose_account(excluded=()):
        excluded = set(excluded)
        if rng.random() < 0.35:
            candidates = [int(a) for a in recurring_accounts if int(a) not in excluded]
            if candidates:
                return int(rng.choice(candidates))
        candidates = np.array([a for a in range(num_accounts) if a not in excluded],dtype=np.int64)
        return int(rng.choice(candidates))
    remaining = n_fraud
    ring_id = 0
    while remaining > 0:
        valid_mule_counts = [m for m in range(4, 9) if remaining - 2 * m == 0 or remaining - 2 * m >= 8]
        if not valid_mule_counts:
            raise ValueError(f"Cannot allocate {remaining} fraud edges into complete rings." )
        num_mules = int(rng.choice(valid_mule_counts))
        edges_per_ring = 2 * num_mules
        orchestrator = choose_account()
        collector = choose_account(excluded=[orchestrator])

        available = np.setdiff1d(all_accounts,[orchestrator, collector])

        mules = rng.choice(available,size=num_mules,replace=False)

        max_window = min(900, horizon_seconds)

        window = int(rng.integers(60, max_window + 1))

        start = int(rng.integers(0, horizon_seconds - window + 1))

        send_offsets = np.linspace(0,window // 3,num_mules,dtype=np.int64)

        forward_offsets = np.linspace(2 * window // 3,window,num_mules,dtype=np.int64)

        for j, mule in enumerate(mules):

            fraud_src.append(orchestrator)
            fraud_dst.append(int(mule))

            fraud_t.append(
                start + int(send_offsets[j])
            )

            fraud_ring_ids.append(ring_id)

            fraud_src.append(int(mule))
            fraud_dst.append(collector)

            fraud_t.append(
                start + int(forward_offsets[j])
            )

            fraud_ring_ids.append(ring_id)

        remaining -= edges_per_ring
        ring_id += 1

    fraud_src = np.asarray(
        fraud_src,
        dtype=np.int64
    )

    fraud_dst = np.asarray(
        fraud_dst,
        dtype=np.int64
    )

    fraud_t = np.asarray(
        fraud_t,
        dtype=np.int64
    )

    fraud_ring_ids = np.asarray(
        fraud_ring_ids,
        dtype=np.int64
    )

    src = np.concatenate([
        benign_src,
        fraud_src
    ]).astype(np.int64)

    dst = np.concatenate([
        benign_dst,
        fraud_dst
    ]).astype(np.int64)

    t = np.concatenate([
        benign_t,
        fraud_t
    ]).astype(np.int64)

    y = np.concatenate([
        np.zeros(n_benign, dtype=np.int64),
        np.ones(n_fraud, dtype=np.int64)
    ])

    # -1 denotes a benign transaction.
    # Non-negative values identify fraud rings.
    ring_ids = np.concatenate([
        np.full(n_benign, -1, dtype=np.int64),
        fraud_ring_ids
    ])

    msg = np.zeros(
        (num_edges, edge_dim),
        dtype=np.float32
    )

    after_shift = t >= shift_timestamp
    before_shift = ~after_shift

    fraud_mask = y == 1
    benign_mask = y == 0


    amount = np.empty(
        num_edges,
        dtype=np.float64
    )

    amount[benign_mask & before_shift] = rng.lognormal(
        mean=7.0,
        sigma=1.2,
        size=np.sum(benign_mask & before_shift)
    )

    amount[benign_mask & after_shift] = rng.lognormal(
        mean=6.9,
        sigma=1.2,
        size=np.sum(benign_mask & after_shift)
    )

    amount[fraud_mask] = 0.0

    reporting_threshold = 10_000.0

    for rid in np.unique(fraud_ring_ids):

        indices = np.flatnonzero(
            ring_ids == rid
        )

        incoming_idx = indices[0::2]
        outgoing_idx = indices[1::2]

        incoming_before = (
            t[incoming_idx] < shift_timestamp
        )

        incoming_after = ~incoming_before

        amount[incoming_idx[incoming_before]] = rng.uniform(
            0.85 * reporting_threshold,
            0.99 * reporting_threshold,
            size=incoming_before.sum()
        )

        amount[incoming_idx[incoming_after]] = rng.uniform(
            0.40 * reporting_threshold,
            0.65 * reporting_threshold,
            size=incoming_after.sum()
        )

        forwarding_fraction = rng.uniform(
            0.97,
            0.995,
            size=len(outgoing_idx)
        )

        amount[outgoing_idx] = (
            amount[incoming_idx] * forwarding_fraction
        )

    log_amount = np.log1p(amount)

    msg[:, 0] = log_amount.astype(np.float32)

    global_mean = 7.0
    global_std = 1.2

    amount_zscore = (
        log_amount - global_mean
    ) / global_std

    msg[:, 1] = amount_zscore.astype(np.float32)


    channels = np.empty(
        num_edges,
        dtype=np.int64
    )

    benign_before_probs = [0.55, 0.25, 0.15, 0.05]
    benign_after_probs = [0.35, 0.25, 0.25, 0.15]

    fraud_before_probs = [0.45, 0.25, 0.20, 0.10]
    fraud_after_probs = [0.30, 0.25, 0.30, 0.15]

    mask = benign_mask & before_shift

    channels[mask] = rng.choice(
        4,
        size=mask.sum(),
        p=benign_before_probs
    )

    mask = benign_mask & after_shift

    channels[mask] = rng.choice(
        4,
        size=mask.sum(),
        p=benign_after_probs
    )

    mask = fraud_mask & before_shift

    channels[mask] = rng.choice(
        4,
        size=mask.sum(),
        p=fraud_before_probs
    )

    mask = fraud_mask & after_shift

    channels[mask] = rng.choice(
        4,
        size=mask.sum(),
        p=fraud_after_probs
    )

    msg[
        np.arange(num_edges),
        2 + channels
    ] = 1.0

    device_prob = np.full(
        num_edges,
        0.10
    )

    device_prob[fraud_mask & before_shift] = 0.18
    device_prob[fraud_mask & after_shift] = 0.13

    msg[:, 6] = rng.binomial(
        1,
        device_prob
    ).astype(np.float32)

    geo_prob = np.full(
        num_edges,
        0.08
    )

    geo_prob[fraud_mask & before_shift] = 0.14
    geo_prob[fraud_mask & after_shift] = 0.11

    msg[:, 7] = rng.binomial(
        1,
        geo_prob
    ).astype(np.float32)

    hour = (t % 86400) / 3600.0

    msg[:, 8] = np.sin(
        2 * np.pi * hour / 24
    ).astype(np.float32)

    msg[:, 9] = np.cos(
        2 * np.pi * hour / 24
    ).astype(np.float32)

    day = (t // 86400) % 7

    msg[:, 10] = (
        day / 6.0
    ).astype(np.float32)

    msg[:, 11] = (
        day >= 5
    ).astype(np.float32)

    msg[:, 12:16] = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(num_edges, 4)
    ).astype(np.float32)

    assert msg.shape == (num_edges, 16)
    assert msg.dtype == np.float32
    assert np.all(np.isfinite(msg))

    order = np.argsort(
        t,
        kind="stable"
    )

    src = src[order]
    dst = dst[order]
    t = t[order]
    y = y[order]
    msg = msg[order]
    ring_ids = ring_ids[order]

    assert len(src) == num_edges
    assert len(dst) == num_edges
    assert len(t) == num_edges
    assert len(y) == num_edges
    assert len(ring_ids) == num_edges

    assert np.all(src >= 0)
    assert np.all(src < num_accounts)
    assert np.all(dst >= 0)
    assert np.all(dst < num_accounts)

    assert np.all(src != dst)

    assert np.all(t >= 0)
    assert np.all(t <= horizon_seconds)
    assert np.all(t[:-1] <= t[1:])

    assert np.sum(y == 1) == n_fraud
    assert np.sum(y == 0) == n_benign

    assert np.all(ring_ids[y == 0] == -1)
    assert np.all(ring_ids[y == 1] >= 0)

    for rid in np.unique(ring_ids[ring_ids >= 0]):

        idx = np.flatnonzero(ring_ids == rid)

        ring_src = src[idx]
        ring_dst = dst[idx]
        ring_t = t[idx]

        assert 8 <= len(idx) <= 16
        assert len(idx) % 2 == 0

        num_mules = len(idx) // 2

        source_accounts, source_counts = np.unique(
            ring_src,
            return_counts=True
        )
        orchestrator = source_accounts[np.argmax(source_counts)]

        destination_accounts, destination_counts = np.unique(
            ring_dst,
            return_counts=True
        )
        collector = destination_accounts[
            np.argmax(destination_counts)
        ]

        incoming_mask = ring_src == orchestrator
        outgoing_mask = ring_dst == collector

        incoming_src = ring_src[incoming_mask]
        incoming_dst = ring_dst[incoming_mask]
        incoming_t = ring_t[incoming_mask]

        outgoing_src = ring_src[outgoing_mask]
        outgoing_dst = ring_dst[outgoing_mask]
        outgoing_t = ring_t[outgoing_mask]

        assert len(incoming_src) == num_mules
        assert len(outgoing_src) == num_mules

        assert np.all(incoming_src == orchestrator)
        assert np.all(outgoing_dst == collector)

        assert len(np.unique(incoming_dst)) == num_mules
        assert len(np.unique(outgoing_src)) == num_mules

        assert np.array_equal(
            np.sort(incoming_dst),
            np.sort(outgoing_src)
        )

        incoming_time_by_mule = dict(
            zip(incoming_dst.tolist(), incoming_t.tolist())
        )

        outgoing_time_by_mule = dict(
            zip(outgoing_src.tolist(), outgoing_t.tolist())
        )

        for mule in incoming_time_by_mule:
            assert (
                outgoing_time_by_mule[mule]
                > incoming_time_by_mule[mule]
            )

        assert np.all(incoming_mask | outgoing_mask)
        assert not np.any(incoming_mask & outgoing_mask)

        duration = ring_t.max() - ring_t.min()

        assert 60 <= duration <= 900

    stream = TemporalStream(
        src=src.astype(np.int64),
        dst=dst.astype(np.int64),
        t=t.astype(np.int64),
        msg=msg.astype(np.float32),
        y=y.astype(np.int64)
    )

    metadata = {
        "ring_ids": ring_ids.astype(np.int64),
        "shift_timestamp": shift_timestamp
    }

    return stream, metadata