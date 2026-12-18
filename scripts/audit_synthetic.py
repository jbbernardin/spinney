"""Independent tabular fidelity audit. See docs/audit-synthetic.md."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, TypedDict

import numpy as np
from sklearn.base import BaseEstimator


@dataclass(frozen=True)
class Split:
    """Raw rows for a balanced comparison, with the second class positive."""

    train_a: np.ndarray
    train_b: np.ndarray
    test_a: np.ndarray
    test_b: np.ndarray


class Estimate(TypedDict):
    """Held-out AUC, its orientation-free value and raw 95% interval."""

    auc: float
    folded: float
    ci95: list[float]


def estimate(negative: np.ndarray, positive: np.ndarray, seed: int) -> Estimate:
    """Compare held-out scores using stratified bootstrap or DeLong uncertainty."""
    raise NotImplementedError


def evaluate(model: BaseEstimator, split: Split, seed: int) -> Estimate:
    """Fit an unfitted detector on training rows only and score the test rows."""
    raise NotImplementedError


def decisions(results: Sequence[Estimate]) -> dict[str, bool]:
    """Return screen and equivalent flags across all primary estimates."""
    raise NotImplementedError


def audit(fit: Path, real: Path, synthetic: Path, seed: int) -> dict[str, Any]:
    """Validate CSVs or raise ValueError, then return the JSON-ready report."""
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Read CLI options, print one JSON report or diagnose errors on stderr."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
