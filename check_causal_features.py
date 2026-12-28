import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "week-1"))

from stubs.causal_features import extract_causal_rolling_features

data = np.load("data/raw/d4.npz")

src = data["src"].copy()
dst = data["dst"].copy()
t = data["t"].copy()

# Choose a prefix ending at a timestamp boundary.
cut = int(0.7 * len(t))
cut = np.searchsorted(t, t[cut], side="left")

print("Total events:", len(t))
print("Prefix events:", cut)

# Original features.
original, names = extract_causal_rolling_features(src, dst, t)

# Perturb only future interactions.
src_changed = src.copy()
dst_changed = dst.copy()

rng = np.random.default_rng(123)
src_changed[cut:] = rng.integers(0, 5000, len(src) - cut)
dst_changed[cut:] = rng.integers(0, 5000, len(dst) - cut)

perturbed, _ = extract_causal_rolling_features(
    src_changed,
    dst_changed,
    t,
)

# Earlier features must remain bit-for-bit identical.
identical = np.array_equal(
    original[:cut],
    perturbed[:cut],
)

print("Future perturbation invariant:", identical)

if not identical:
    raise AssertionError("Future events changed past features!")

print("PASS: Future perturbation invariance.")