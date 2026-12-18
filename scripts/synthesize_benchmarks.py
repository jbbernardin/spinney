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
blocks provides no privacy guarantee.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

if __package__:
    from . import generate_real_benchmarks as real
else:
    import generate_real_benchmarks as real


def split_rows(rows: Sequence[real.Row], seed: int) -> real.Split:
    """Keep one observed row per feature tuple and shuffle groups by seed.

    Allocate about 55% to train, 5% to calibration and 40% to evaluation.
    Raise ValueError if three nonempty partitions are impossible.
    """
    raise NotImplementedError


def synthesize(fit: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return count seeded rows in AT, V, AP, RH, PE order using only fit.

    Take two blocks of at least two columns from distinct local donors.
    Preserve donor values exactly and exclude fit and repeated feature tuples.
    Raise ValueError if the requested number of new tuples cannot be produced.
    """
    raise NotImplementedError


def generate(out: Path, cache: Path, offline: bool, seed: int) -> None:
    """Load verified POWER rows and write fit.csv, real.csv and synthetic.csv.

    Use headerless target-last tables and match the full real evaluation count.
    Use real.train once on fit for a 100-tree, 31-leaf regression model.
    Write cases/power_plant_real and cases/power_plant_synthetic with shared
    model and calibration files and feature-only evaluation rows.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Parse --cache, --offline, --out and --seed and run generation.

    Return zero on success. Report expected failures on stderr and return
    a nonzero status.
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
