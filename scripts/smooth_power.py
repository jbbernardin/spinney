"""Opt-in synthesis for headerless AT,V,AP,RH,PE rows. See docs/smooth-power.md."""

import argparse
import json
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


def smooth(fit: np.ndarray, count: int, seed: int, *, centered: bool = False) -> np.ndarray:
    """Return count new five-column rows from distinct seeded anchors.

    Require finite rows with at most two decimals, unique feature tuples and
    1 <= count <= len(fit).
    Use up to 12 standardized nearest neighbors including PE in the distance.
    Centered mode uses eight neighbors, with extra weight on V, and
    samples around a blend of the anchor and local mean.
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
    if centered:
        # V takes repeated operating levels. Prefer similar levels locally.
        scaled[:, V_COLUMN] *= 8.0
    k = min(8 if centered else NEIGHBORS, len(fit) - 1)
    # The anchor itself is the unique nearest point, so drop the first column.
    _, neighbors = cKDTree(scaled).query(scaled[anchors], k=k + 1)
    neighbors = neighbors[:, 1:]

    low, high = fit.min(axis=0), fit.max(axis=0)
    seen = set(map(tuple, fit[:, :4]))
    rows = np.empty((count, 5))
    for i, (anchor, near) in enumerate(zip(anchors, neighbors)):
        origin = fit[anchor]
        offsets = fit[near] - origin
        if centered:
            # Separate displacement towards the local mean from covariance.
            mean = offsets.mean(axis=0)
            origin = origin + 0.2 * mean
            offsets -= mean
        for _ in range(RETRIES):
            weights = rng.standard_normal(k)
            row = origin + SCALE / math.sqrt(k) * (weights @ offsets)
            # Adding 0.0 turns -0.0 into 0.0 so output never prints "-0.00".
            row = np.round(np.clip(row, low, high), DECIMALS) + 0.0
            row[V_COLUMN] = fit[anchor, V_COLUMN]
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


def write_case(source: Path, destination: Path, rows: np.ndarray,
               seed: int, centered: bool) -> None:
    """Copy only the model and calibration. Do not read real evaluation rows."""
    meta = json.loads((source / "case.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("dataset") != "power_plant_real" or (
            meta.get("features") != 4 or meta.get("objective") != "regression"):
        raise ValueError("expected a four-feature power_plant_real regression case")
    model = (source / "model.txt").read_bytes()
    calibration = (source / "calibration.csv").read_bytes()
    meta.update(dataset="power_plant_centered" if centered else "power_plant_smooth",
                rows=len(rows))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "model.txt").write_bytes(model)
    (destination / "calibration.csv").write_bytes(calibration)
    np.savetxt(destination / "rows.csv", rows[:, :4], delimiter=",", fmt="%.2f")
    (destination / "synthesis.json").write_text(
        json.dumps({"seed": seed, "centered": centered}) + "\n", encoding="utf-8")
    (destination / "case.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Read --fit, apply smooth with --count and --seed, and write --output.

    Report invalid input or failed synthesis on stderr and exit nonzero.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--centered", action="store_true",
                        help="draw from the local centered covariance")
    parser.add_argument("--case-from", type=Path,
                        help="paired real case whose model and calibration to reuse")
    parser.add_argument("--case-out", type=Path,
                        help="new directory for the smoothed benchmark case")
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.case_from) != bool(args.case_out):
        parser.error("--case-from and --case-out must be supplied together")
    try:
        if args.fit.resolve() == args.output.resolve():
            raise ValueError("output must differ from fit")
        fit = np.loadtxt(args.fit, delimiter=",", ndmin=2)
        rows = smooth(fit, args.count, args.seed, centered=args.centered)
        if args.case_from:
            write_case(args.case_from, args.case_out, rows, args.seed, args.centered)
        np.savetxt(args.output, rows, delimiter=",", fmt=f"%.{DECIMALS}f")
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        sys.exit(f"smooth_power: {error}")


if __name__ == "__main__":
    main()
