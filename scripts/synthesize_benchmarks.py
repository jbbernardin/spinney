"""Build paired real and synthetic power plant workloads on demand.

Run python3 scripts/synthesize_benchmarks.py --cache DIR --offline --out DIR --seed 42
with numpy, openpyxl and lightgbm installed. Omit --offline to allow a cache fill.

Source: Pınar Tüfekci and Heysem Kaya, Combined Cycle Power Plant, UCI
https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

Split distinct first-sheet feature tuples into fit, calibration and real
evaluation sets. Recombine blocks of measurements from nearby fit rows in
standardized space, keeping PE with a donor block. This approximates local
dependence and can miss rare combinations. Reusing measured values and
blocks provides no privacy guarantee. See docs/synthetic-benchmarks.md.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np

if __package__:
    from . import generate_benchmarks
    from . import generate_real_benchmarks as real
else:
    import generate_benchmarks
    import generate_real_benchmarks as real

SEED = 42
TREES = 100
LEAVES = 31
NEIGHBORS = 10
ATTEMPTS_PER_ROW = 100
CASES = ("power_plant_real", "power_plant_synthetic")


def split_rows(rows: Sequence[real.Row], seed: int) -> real.Split:
    """Keep one observed row per feature tuple and shuffle groups by seed.

    Allocate about 55% to train, 5% to calibration and 40% to evaluation.
    Raise ValueError if three nonempty partitions are impossible.
    """
    first: dict[tuple[float, ...], real.Row] = {}
    for row in rows:
        first.setdefault(row.features, row)
    keys = sorted(first)
    random.Random(seed).shuffle(keys)
    # Equal-size detector train and test partitions for the paired audit.
    evaluation = max(1, 2 * round(0.20 * len(keys)))
    calibration = max(1, round(0.05 * len(keys)))
    if evaluation + calibration >= len(keys):
        raise ValueError(
            f"cannot split {len(keys)} distinct feature tuples into nonempty "
            "fit, calibration and evaluation sets"
        )
    chosen = [first[key] for key in keys]
    return real.Split(
        train=chosen[evaluation + calibration:],
        evaluation=chosen[:evaluation],
        calibration=chosen[evaluation:evaluation + calibration],
    )


def _neighbors(fit: np.ndarray, k: int) -> np.ndarray:
    """Return the k nearest other rows of each row in standardized space."""
    scale = fit.std(axis=0)
    scale[scale == 0] = 1.0
    z = (fit - fit.mean(axis=0)) / scale
    norms = (z * z).sum(axis=1)
    result = np.empty((len(z), k), dtype=np.intp)
    # Chunk the distance matrix so memory stays linear in the table size.
    for start in range(0, len(z), 512):
        stop = min(start + 512, len(z))
        distances = norms[start:stop, None] + norms[None, :] - 2.0 * z[start:stop] @ z.T
        distances[np.arange(stop - start), np.arange(start, stop)] = np.inf
        result[start:stop] = np.argpartition(distances, k - 1, axis=1)[:, :k]
    return result


def synthesize(fit: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return count seeded rows in AT, V, AP, RH, PE order using only fit.

    Take two blocks of at least two columns from distinct local donors.
    Preserve donor values exactly and exclude fit and repeated feature tuples.
    Raise ValueError if the requested number of new tuples cannot be produced.
    """
    fit = np.asarray(fit, dtype=np.float64)
    if fit.ndim != 2 or fit.shape[1] < 4 or len(fit) < 2:
        raise ValueError("fit needs at least two rows and four columns, target last")
    if not np.isfinite(fit).all():
        raise ValueError("fit contains nonfinite values")
    if count < 0:
        raise ValueError(f"count must be nonnegative, got {count}")
    rows, columns = fit.shape
    neighbors = _neighbors(fit, min(NEIGHBORS, rows - 1))
    seen = {tuple(row[:-1]) for row in fit.tolist()}
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(ATTEMPTS_PER_ROW * count):
        if len(result) == count:
            break
        # Nearby donors approximate local dependence. Rejections can bias marginals.
        anchor = int(rng.integers(rows))
        donor = int(neighbors[anchor, rng.integers(neighbors.shape[1])])
        size = int(rng.integers(2, columns - 1))
        block = rng.choice(columns, size, replace=False)
        candidate = fit[anchor].copy()
        candidate[block] = fit[donor, block]
        key = tuple(candidate[:-1].tolist())
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    if len(result) < count:
        raise ValueError(
            f"produced only {len(result)} of {count} new feature tuples after "
            f"{ATTEMPTS_PER_ROW * count} attempts; fit has too few local recombinations"
        )
    return np.array(result, dtype=np.float64).reshape(count, columns)


def _table(rows: Sequence[real.Row]) -> np.ndarray:
    return np.array([(*row.features, row.target) for row in rows], dtype=np.float64)


def generate(out: Path, cache: Path, offline: bool, seed: int) -> None:
    """Load verified POWER rows and write fit.csv, real.csv and synthetic.csv.

    Use headerless target-last tables and match the full real evaluation count.
    Use real.train once on fit for a 100-tree, 31-leaf regression model.
    Write cases/power_plant_real and cases/power_plant_synthetic with shared
    model and calibration files and feature-only evaluation rows.
    """
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output directory {out} is not empty; choose a clean one")
    power = next(table for table in real.datasets() if table.source == real.POWER)
    split = split_rows(real.read_rows(power, real.archive_bytes(real.POWER, cache, offline)), seed)
    fit = _table(split.train)
    held = _table(split.evaluation)
    synthetic = synthesize(fit, len(held), seed)

    booster = real.train(
        split.train, objective="regression", trees=TREES, leaves=LEAVES, seed=seed
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("fit", fit), ("real", held), ("synthetic", synthetic)):
        generate_benchmarks._write_rows_csv(out / f"{name}.csv", table)

    for name, table in zip(CASES, (held, synthetic)):
        case = out / "cases" / name
        generate_benchmarks._write_case(
            case,
            booster,
            table[:, :-1],
            dataset=name,
            objective="regression",
            requested_leaves=LEAVES,
            features=power.features,
        )
        generate_benchmarks._write_rows_csv(
            case / "calibration.csv", [row.features for row in split.calibration]
        )

    manifest = {
        "cases": [f"cases/{name}" for name in CASES],
        "seed": seed,
        "columns": list(real.POWER_COLUMNS),
        "source": real._provenance(real.POWER),
        "fit_rows": len(fit),
        "calibration_rows": len(split.calibration),
        "real_rows": len(held),
        "synthetic_rows": len(synthetic),
        "model": {"trees": TREES, "leaves": LEAVES, "trained_on": "fit.csv"},
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --cache, --offline, --out and --seed and run generation.

    Return zero on success. Report expected failures on stderr and return
    a nonzero status.
    """
    parser = argparse.ArgumentParser(
        description="Write paired real and synthetic power plant benchmark cases."
    )
    parser.add_argument(
        "--cache", type=Path, required=True,
        help="Directory holding the original UCI ZIP archive (downloaded on a miss).",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Never download; fail if the archive is missing from the cache.",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("target/synthetic-benchmarks"),
        help="Clean output directory (default: target/synthetic-benchmarks).",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help=f"Split, synthesis and training seed ({SEED})."
    )
    args = parser.parse_args(argv)
    try:
        generate(args.out, args.cache, args.offline, args.seed)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote fit, real and synthetic tables and cases to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
