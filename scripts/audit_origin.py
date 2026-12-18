"""Fit-aware origin stress test. See docs/audit-origin.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def detector_inputs(fit: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Append exact column hits, feature and joint distances, then pair hits.

    Use fit population standard deviations (unit scale for constants) for
    both Euclidean searches. Include the target in hits and joint distances.
    Order pairs by increasing (i, j), i < j. Avoid full distance matrices.
    """
    raise NotImplementedError


def audit(fit: Path, real: Path, synthetic: Path, seed: int) -> dict[str, Any]:
    """Validate CSVs, score both detectors on a shared holdout and report KS.

    Return the JSON-ready report described in docs/audit-origin.md. Reuse
    audit_synthetic validation, conditional estimates and decision rules.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Print one JSON report or diagnose invalid input on stderr and return 2."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
