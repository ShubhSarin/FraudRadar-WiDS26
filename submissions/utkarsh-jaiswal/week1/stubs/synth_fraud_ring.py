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
    """Generate D4: an unipartite directed payment CTDG with smurfing/burst rings.

    Required Properties (per FraudRadar Spec):
    1. Unipartite directed graph: any account in `[0, num_accounts)` can send (`src`)
       and receive (`dst`), with `src[i] != dst[i]`.
    2. Background commerce (~`1 - fraud_rate` edges, `y = 0`): recurring accounts with
       skewed hub popularity and realistic timestamps across `[0, horizon_seconds]`.
    3. Planted smurfing / burst rings (~`fraud_rate` edges, `y = 1`): coordinated fan-out /
       fan-in or multi-hop mule bursts within tight temporal windows (`60s - 900s`), with
       some bad actors recurring across multiple rings.
    4. Mid-stream regime shift around `0.5 * horizon_seconds` (e.g., shifting split-amount
       distributions and channel features so static feature thresholds degrade).
    5. Metadata dict returning `"ring_ids"` (per-edge ring ID or `-1` for benign) and
       `"shift_timestamp"` so Week 4 camouflage & error analyses can slice by ring!

    Returns:
        stream: Chronologically sorted `TemporalStream` (`int64` src/dst/t/y, `float32` msg).
        metadata: Dict containing ground-truth ring annotations and shift timestamp.
    """
    if num_accounts<2:
        raise ValueError("At least 2 accounts are required.")

    if num_edges<=0 or horizon_seconds<=0:
        raise ValueError("num_edges and horizon_seconds must be positive.")

    if not 0<=fraud_rate<1:
        raise ValueError("fraud_rate must be between 0 and 1.")

    if edge_dim<1:
        raise ValueError("edge_dim must be at least 1.")

    rng=np.random.default_rng(seed)
    num_fraud= int(round(num_edges*fraud_rate))
    num_normal=num_edges-num_fraud
    shift_timestamp=horizon_seconds//2

    popularity=np.arange(1,num_accounts+1)**-1.2
    popularity=popularity/popularity.sum()
    normal_src=rng.choice(
        num_accounts,size=num_normal,p=popularity)

    normal_dst = rng.choice(
        num_accounts,size=num_normal,p=popularity)
    same =normal_src== normal_dst
    while np.any(same):
        normal_dst[same]=rng.choice(
            num_accounts,size=np.sum(same),p=popularity)
        same=normal_src==normal_dst

    normal_t=rng.integers(
        0, horizon_seconds+1,size=num_normal)

    normal_y=np.zeros(num_normal,dtype=np.int64)
    normal_ring_ids=np.full(num_normal,-1,dtype=np.int64)

    fraud_src = []
    fraud_dst = []
    fraud_t = []
    fraud_ring_ids = []

    shared_actors=rng.choice(
        num_accounts,size=min(50,num_accounts),replace=False)
    num_rings=max(1,(num_fraud+19)//20) if num_fraud else 0

    for ring_id in range(num_rings):
        remaining=num_fraud-len(fraud_src)
        ring_size=min(remaining, max(1, num_fraud // num_rings))

        if ring_id==num_rings-1:
            ring_size=remaining
        fresh_count=min(5, num_accounts - len(shared_actors))

        fresh_actors=rng.choice(
            np.setdiff1d(np.arange(num_accounts), shared_actors),
            size=fresh_count,
            replace=False,)
        
        ring_nodes = np.concatenate([
            rng.choice(shared_actors, size=3, replace=False),fresh_actors])
        mule=ring_nodes[0]
        burst_duration = int(rng.integers(60, 901))
        burst_start = int(rng.integers(0,max(1, horizon_seconds - burst_duration + 1)))

        for j in range(ring_size):

            pattern = j % 3

            if pattern == 0:
                # Fan-out: one account sends to many accounts
                src = mule
                dst = rng.choice(ring_nodes[1:])

            elif pattern == 1:
                # Fan-in: many accounts send to one account
                src = rng.choice(ring_nodes[1:])
                dst = mule

            else:
                # Multi-hop transaction
                src = rng.choice(ring_nodes[1:])
                dst = rng.choice(ring_nodes[1:])

                while src == dst:
                    dst = rng.choice(ring_nodes[1:])

            fraud_src.append(src)
            fraud_dst.append(dst)

            fraud_t.append(
                burst_start + int(rng.integers(0, burst_duration + 1))
            )

            fraud_ring_ids.append(ring_id)

    fraud_src=np.array(fraud_src,dtype=np.int64)
    fraud_dst=np.array(fraud_dst,dtype=np.int64)
    fraud_t=np.array(fraud_t,dtype=np.int64)
    fraud_ring_ids = np.array(fraud_ring_ids,dtype=np.int64)

    fraud_y=np.ones(num_fraud,dtype=np.int64)

    src=np.concatenate([normal_src,fraud_src])
    dst=np.concatenate([normal_dst,fraud_dst])
    t=np.concatenate([normal_t,fraud_t])

    y=np.concatenate([normal_y,fraud_y])

    ring_ids=np.concatenate([normal_ring_ids,fraud_ring_ids])

    msg = np.zeros((num_edges, edge_dim), dtype=np.float32)

    # Transaction amount changes after the regime shift
    before_shift=t<shift_timestamp

    amounts = np.zeros(num_edges)

    amounts[before_shift] = rng.lognormal( mean=7.0, sigma=1.0, size=np.sum(before_shift))

    amounts[~before_shift] = rng.lognormal(mean=8.0, sigma=1.0, size=np.sum(~before_shift))
    amounts[y == 1] = rng.lognormal(mean=6.0,sigma=0.5,size=np.sum(y==1))

    msg[:,0]=amounts
    msg[:,1]=np.log1p(amounts)
    hour = (t % 86400) / 3600

    msg[:,2]=np.sin(2*np.pi*hour/24)
    msg[:,3]=np.cos(2*np.pi*hour/24)

    day = t / 86400

    msg[:,4]=np.sin(2*np.pi*day/30)
    msg[:,5]=np.cos(2*np.pi*day/30)
    msg[:, 6] = rng.integers(0, 4, size=num_edges)

    for col in range(7, edge_dim):
        msg[:, col] = rng.normal(0, 1, size=num_edges)

        order = np.argsort(t, kind="stable")

    src=src[order]
    dst=dst[order]
    t=t[order]
    y=y[order]
    msg=msg[order]
    ring_ids=ring_ids[order]

    stream = TemporalStream(
        src=src.astype(np.int64),
        dst=dst.astype(np.int64),
        t=t.astype(np.int64),
        msg=msg.astype(np.float32),
        y=y.astype(np.int64),)

    metadata = {
        "ring_ids": ring_ids,
        "shift_timestamp": int(shift_timestamp),}

    return stream, metadata


    raise NotImplementedError("Implement generate_synthetic_fraud_ctdg in Week 1 (Days 1-2).")
