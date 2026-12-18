"""Synthesize headerless AT,V,AP,RH,PE rows by local rotation. See docs/rotate-power.md."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

try:
    from scripts import smooth_power
except ImportError:  # Run directly as scripts/rotate_power.py.
    import smooth_power

GROUP = 8
NEIGHBORS = 96
V_COLUMN = 1
V_WEIGHT = 5.0
DECIMALS = 2

# Orthonormal basis of the seven-dimensional space perpendicular to the
# constant vector. QR of [1, e1, ..., e7] is full rank, so drop its first column.
_BASIS = np.linalg.qr(np.column_stack([np.ones(GROUP), np.eye(GROUP)[:, :-1]]))[0][:, 1:]


def _groups(fit: np.ndarray, rng: np.random.Generator) -> list[np.ndarray]:
    """Return disjoint groups of eight fit indices, anchor first.

    Visit rng.permutation(len(fit)) in order. Query a cKDTree for up to
    96 neighbors including self in standardized five-column space with V
    scaled by five. Ignore constant columns. Skip used anchors and groups
    lacking seven unused neighbors, consuming only complete groups.
    """
    order = rng.permutation(len(fit))
    std = fit.std(axis=0)
    scaled = fit / np.where(std > 0, std, 1.0)
    scaled[:, V_COLUMN] *= V_WEIGHT
    k = min(NEIGHBORS, len(fit))
    near = cKDTree(scaled).query(scaled, k=k)[1].reshape(len(fit), k)
    unused = np.ones(len(fit), dtype=bool)
    groups = []
    for anchor in order:
        if not unused[anchor]:
            continue
        candidates = near[anchor]
        others = candidates[unused[candidates] & (candidates != anchor)][: GROUP - 1]
        if len(others) < GROUP - 1:
            continue
        group = np.concatenate(([anchor], others))
        unused[group] = False
        groups.append(group)
    return groups


def _haar(rng: np.random.Generator) -> np.ndarray:
    """Draw a Haar orthogonal 7 by 7 matrix by Gaussian QR with diagonal sign correction."""
    q, r = np.linalg.qr(rng.standard_normal((GROUP - 1, GROUP - 1)))
    return q * np.sign(np.diag(r))


def _rotate_group(group: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rotate eight rows before V restoration, clipping or rounding.

    For a deterministic QR basis Q perpendicular to the constant vector,
    return mean + Q R Q.T (group - mean) using a fresh Haar draw R.
    Preserve all five column means and the full covariance matrix.
    """
    mean = group.mean(axis=0)
    return mean + _BASIS @ (_haar(rng) @ (_BASIS.T @ (group - mean)))


def rotate(fit: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Use only smooth_power._validate(fit, count) and seeded randomness.

    Rotate disjoint groups, restore each group's V values, clip to fit
    bounds and round to hundredths. Sample count rows without replacement,
    excluding feature matches with fit and earlier output. Fail clearly
    if complete groups cannot supply enough distinct new feature rows.
    """
    fit = smooth_power._validate(fit, count)
    rng = np.random.default_rng(seed)
    groups = _groups(fit, rng)
    if GROUP * len(groups) < count:
        raise RuntimeError(
            f"only {len(groups)} complete groups of {GROUP}, too few for {count} rows")
    low, high = fit.min(axis=0), fit.max(axis=0)
    seen = set(map(tuple, fit[:, :4]))
    rows = []
    for group in groups:
        rotated = _rotate_group(fit[group], rng)
        # Give each member's V level to the rotated row of the same V rank.
        order = np.argsort(rotated[:, V_COLUMN], kind="stable")
        rotated[order, V_COLUMN] = np.sort(fit[group, V_COLUMN])
        # Adding 0.0 turns -0.0 into 0.0 so output never prints "-0.00".
        rotated = np.round(np.clip(rotated, low, high), DECIMALS) + 0.0
        for row in rotated:
            key = tuple(row[:4])
            if key not in seen:
                seen.add(key)
                rows.append(row)
    if len(rows) < count:
        raise RuntimeError(f"only {len(rows)} new feature rows, fewer than {count}")
    return np.array(rows)[rng.choice(len(rows), size=count, replace=False)]


def write_case(source: Path, destination: Path, rows: np.ndarray, seed: int) -> None:
    """Export a new power_plant_rotated case with seed and rotation metadata.

    Reuse the real regression case's model and calibration, never its
    evaluation rows. Write only the four synthetic features to rows.csv.
    """
    meta = json.loads((source / "case.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("dataset") != "power_plant_real" or (
            meta.get("features") != 4 or meta.get("objective") != "regression"):
        raise ValueError("expected a four-feature power_plant_real regression case")
    model = (source / "model.txt").read_bytes()
    calibration = (source / "calibration.csv").read_bytes()
    meta.update(dataset="power_plant_rotated", rows=len(rows))
    synthesis = {"seed": seed, "method": "rotation", "group": GROUP,
                 "neighbors": NEIGHBORS, "v_weight": V_WEIGHT}
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "model.txt").write_bytes(model)
    (destination / "calibration.csv").write_bytes(calibration)
    np.savetxt(destination / "rows.csv", rows[:, :4], delimiter=",", fmt=f"%.{DECIMALS}f")
    (destination / "synthesis.json").write_text(json.dumps(synthesis) + "\n", encoding="utf-8")
    (destination / "case.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _check_paths(fit: Path, output: Path, case_from: Path | None,
                 case_out: Path | None) -> None:
    """Reject an output path that aliases the fit file or lies inside either case directory.

    Resolve symbolic links and compare existing files by identity, so neither
    an alias of the fit nor of a protected case file can be overwritten, and
    the exported rows.csv cannot be replaced by the five-column output.
    """
    target = output.resolve()
    if target == fit.resolve() or (output.exists() and fit.exists() and output.samefile(fit)):
        raise ValueError("output must differ from fit")
    directories = [d for d in (case_from, case_out) if d is not None]
    for directory in directories:
        if target.is_relative_to(directory.resolve()) or (
                directory.is_dir() and target.parent.is_dir() and target.parent.samefile(directory)):
            raise ValueError(f"output must lie outside {directory}")
    if not output.exists():
        return
    for directory in directories:
        if not directory.is_dir():
            continue
        for protected in directory.rglob("*"):
            if protected.is_file() and output.samefile(protected):
                raise ValueError(f"output must not alias {protected}")


def main() -> None:
    """Read --fit, --count and --seed, then write --output as two-decimal CSV.

    Accept --case-from and --case-out together. Report errors on stderr
    with nonzero exit status. Check paths before export and again once
    the new case exists so filesystem aliases cannot overwrite its files.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-from", type=Path,
                        help="paired real case whose model and calibration to reuse")
    parser.add_argument("--case-out", type=Path,
                        help="new directory for the rotated benchmark case")
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.case_from) != bool(args.case_out):
        parser.error("--case-from and --case-out must be supplied together")
    try:
        _check_paths(args.fit, args.output, args.case_from, args.case_out)
        fit = np.loadtxt(args.fit, delimiter=",", ndmin=2)
        rows = rotate(fit, args.count, args.seed)
        if args.case_from:
            write_case(args.case_from, args.case_out, rows, args.seed)
            _check_paths(args.fit, args.output, args.case_from, args.case_out)
        np.savetxt(args.output, rows, delimiter=",", fmt=f"%.{DECIMALS}f")
    except (OSError, ValueError, TypeError, RuntimeError) as error:
        sys.exit(f"rotate_power: {error}")


if __name__ == "__main__":
    main()
