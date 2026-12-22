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

    if num_accounts < 3:
        raise ValueError("At least three accounts are required.")

    if num_edges < 1 or edge_dim < 1:
        raise ValueError("Invalid dataset dimensions.")

    if not 0 < fraud_rate < 1:
        raise ValueError("fraud_rate must be between 0 and 1.")

    if horizon_seconds < 1800:
        raise ValueError("Time horizon is too short.")

    rng = np.random.default_rng(seed)

    num_fraud = int(round(num_edges * fraud_rate))
    num_benign = num_edges - num_fraud

    shift_timestamp = horizon_seconds // 2

    # Allocate event arrays
    src = np.zeros(num_edges, dtype=np.int64)
    dst = np.zeros(num_edges, dtype=np.int64)
    t = np.zeros(num_edges, dtype=np.int64)
    y = np.zeros(num_edges, dtype=np.int64)

    msg = rng.normal(
        0, 1, size=(num_edges, edge_dim)
    ).astype(np.float32)

    ring_ids = np.full(num_edges, -1, dtype=np.int64)

    # 1. Background commerce with skewed account popularity
    popularity = 1.0 / (
        np.arange(1, num_accounts + 1, dtype=np.float64) ** 0.8
    )

    rng.shuffle(popularity)
    popularity /= popularity.sum()

    src[:num_benign] = rng.choice(
        num_accounts,
        size=num_benign,
        p=popularity,
    )

    dst[:num_benign] = rng.choice(
        num_accounts,
        size=num_benign,
        p=popularity,
    )

    # Remove self-transactions
    mask = src[:num_benign] == dst[:num_benign]

    while np.any(mask):
        dst[:num_benign][mask] = rng.choice(
            num_accounts,
            size=int(mask.sum()),
            p=popularity,
        )

        mask = src[:num_benign] == dst[:num_benign]

    t[:num_benign] = rng.integers(
        0,
        horizon_seconds + 1,
        size=num_benign,
        dtype=np.int64,
    )

    # Benign transaction amount
    msg[:num_benign, 0] = rng.lognormal(
        mean=4.5,
        sigma=1.0,
        size=num_benign,
    ).astype(np.float32)

    # Transaction channel
    if edge_dim > 1:
        msg[:num_benign, 1] = rng.integers(
            0, 4, size=num_benign
        )

    # 2. Recurring fraudulent actors
    num_bad_actors = min(
        num_accounts,
        max(3, int(0.03 * num_accounts)),
    )

    bad_actors = rng.choice(
        num_accounts,
        size=num_bad_actors,
        replace=False,
    )

    cursor = num_benign
    ring_id = 0

    # 3. Plant coordinated fraud rings
    while cursor < num_edges:

        remaining = num_edges - cursor

        ring_size = min(
            int(rng.integers(6, 21)),
            remaining,
        )

        duration = int(rng.integers(60, 901))

        start_time = int(
            rng.integers(
                0,
                horizon_seconds - duration + 1,
            )
        )

        ring_times = np.sort(
            rng.integers(
                start_time,
                start_time + duration + 1,
                size=ring_size,
            )
        )

        actor = int(rng.choice(bad_actors))

        other_accounts = np.delete(
            np.arange(num_accounts), actor
        )

        partners = rng.choice(
            other_accounts,
            size=ring_size,
            replace=True,
        )

        end = cursor + ring_size
        sl = slice(cursor, end)

        # Alternate between fan-out, fan-in and mule chains
        pattern = ring_id % 3

        if pattern == 0:
            src[sl] = actor
            dst[sl] = partners

        elif pattern == 1:
            src[sl] = partners
            dst[sl] = actor

        else:
            chain = np.concatenate(
                ([actor], partners)
            )

            for j in range(1, len(chain)):
                if chain[j] == chain[j - 1]:
                    chain[j] = (
                        chain[j] + 1
                    ) % num_accounts

            src[sl] = chain[:-1]
            dst[sl] = chain[1:]

        t[sl] = ring_times
        y[sl] = 1
        ring_ids[sl] = ring_id

        # 4. Mid-stream regime shift
        before_shift = ring_times < shift_timestamp

        amounts_before = rng.lognormal(
            mean=6.0,
            sigma=0.25,
            size=ring_size,
        )

        amounts_after = rng.lognormal(
            mean=4.6,
            sigma=0.8,
            size=ring_size,
        )

        msg[sl, 0] = np.where(
            before_shift,
            amounts_before,
            amounts_after,
        ).astype(np.float32)

        if edge_dim > 1:
            msg[sl, 1] = np.where(
                before_shift,
                3,
                rng.integers(0, 4, size=ring_size),
            ).astype(np.float32)

        cursor = end
        ring_id += 1

    # 5. Stable chronological sorting
    order = np.argsort(t, kind="stable")

    stream = TemporalStream(
        src=src[order],
        dst=dst[order],
        t=t[order],
        msg=msg[order],
        y=y[order],
    )

    metadata = {
        "ring_ids": ring_ids[order],
        "shift_timestamp": int(shift_timestamp),
        "num_accounts": int(num_accounts),
        "num_edges": int(num_edges),
        "num_fraud_edges": int(num_fraud),
        "num_benign_edges": int(num_benign),
        "num_rings": int(ring_id),
        "fraud_rate": float(num_fraud / num_edges),
        "bad_actors": bad_actors.tolist(),
        "seed": int(seed),
    }

    return stream, metadata
