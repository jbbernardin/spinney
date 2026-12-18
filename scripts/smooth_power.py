"""Opt-in synthesis for headerless AT,V,AP,RH,PE rows. See docs/smooth-power.md."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

NEIGHBORS = 12
SCALE = 0.8
DECIMALS = 2
V_COLUMN = 1
RETRIES = 100


def _validate(fit: np.ndarray, count: int) -> np.ndarray:
    fit = np.asarray(fit, dtype=float)
    if fit.ndim != 2 or fit.shape[1] != 5:
        raise ValueError(f"fit must have shape (rows, 5), got {fit.shape}")
    if len(fit) < 2:
        raise ValueError("fit needs at least two rows")
    if not np.isfinite(fit).all():
        raise ValueError("fit contains non-finite values")
    rounded = np.round(fit, DECIMALS)
    # Off-grid inputs could round outside their bounds or onto each other.
    if not np.allclose(fit, rounded, rtol=0, atol=1e-9):
        raise ValueError(f"fit values must have at most {DECIMALS} decimals")
    fit = rounded + 0.0
    if len(np.unique(fit[:, :4], axis=0)) != len(fit):
        raise ValueError("fit has repeated AT,V,AP,RH feature rows")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise TypeError(f"count must be an integer, got {count!r}")
    if not 1 <= count <= len(fit):
        raise ValueError(f"count must be between 1 and {len(fit)}, got {count}")
    return fit


def smooth(fit: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return count new five-column rows from distinct seeded anchors.

    Require finite rows with at most two decimals, unique feature tuples and
    1 <= count <= len(fit).
    Use up to 12 standardized nearest neighbors including PE in the distance.
    Keep anchor V, clip to fit bounds and round to hundredths. Reject feature
    collisions with fit or earlier output. Raise ValueError for invalid inputs
    and fail explicitly if bounded retries cannot produce enough rows.
    """
    fit = _validate(fit, count)
    rng = np.random.default_rng(seed)
    anchors = rng.choice(len(fit), size=count, replace=False)

    # Constant columns contribute nothing to distance instead of dividing by 0.
    std = fit.std(axis=0)
    scaled = (fit - fit.mean(axis=0)) / np.where(std > 0, std, 1.0)
    k = min(NEIGHBORS, len(fit) - 1)
    # The anchor itself is the unique nearest point, so drop the first column.
    _, neighbors = cKDTree(scaled).query(scaled[anchors], k=k + 1)
    neighbors = neighbors[:, 1:]

    low, high = fit.min(axis=0), fit.max(axis=0)
    seen = set(map(tuple, fit[:, :4]))
    rows = np.empty((count, 5))
    for i, (anchor, near) in enumerate(zip(anchors, neighbors)):
        origin = fit[anchor]
        offsets = fit[near] - origin
        for _ in range(RETRIES):
            weights = rng.standard_normal(k)
            row = origin + SCALE / math.sqrt(k) * (weights @ offsets)
            # Adding 0.0 turns -0.0 into 0.0 so output never prints "-0.00".
            row = np.round(np.clip(row, low, high), DECIMALS) + 0.0
            row[V_COLUMN] = origin[V_COLUMN]
            key = tuple(row[:4])
            if key not in seen:
                seen.add(key)
                rows[i] = row
                break
        else:
            raise RuntimeError(
                f"no new feature row for anchor {anchor} after {RETRIES} tries"
            )
    return rows


def main() -> None:
    """Read --fit, apply smooth with --count and --seed, and write --output.

    Report invalid input or failed synthesis on stderr and exit nonzero.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        fit = np.loadtxt(args.fit, delimiter=",", ndmin=2)
        rows = smooth(fit, args.count, args.seed)
        np.savetxt(args.output, rows, delimiter=",", fmt=f"%.{DECIMALS}f")
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        sys.exit(f"smooth_power: {error}")


if __name__ == "__main__":
    main()
