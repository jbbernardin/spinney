"""Fit-aware origin stress test. See docs/audit-origin.md."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

try:
    from scripts import audit_synthetic as prior
except ImportError:  # Run directly as a script, with scripts/ on sys.path.
    import audit_synthetic as prior

CAVEAT = ("Passing cannot establish privacy or indistinguishability. It only means "
          "these fit-aware detectors, at this sample size, found no gap beyond "
          "the margin.")


# Bound each query chunk's distance block to about this many float64 values.
CHUNK_CELLS = 1 << 20


def _nearest(fit: np.ndarray, rows: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Standardized Euclidean distance from each row to its nearest fit row.

    cdist subtracts raw values before dividing by the variance, so large
    shared offsets cannot erase local differences. Each distance block holds
    at most max(CHUNK_CELLS, len(fit)) floats.
    """
    step = max(1, CHUNK_CELLS // len(fit))
    return np.concatenate([cdist(rows[i:i + step], fit, "seuclidean", V=variance).min(axis=1)
                           for i in range(0, len(rows), step)])


def detector_inputs(fit: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Append exact column hits, feature and joint distances, then pair hits.

    Use fit population standard deviations (unit scale for constants) for
    both Euclidean searches. Include the target in hits and joint distances.
    Order pairs by increasing (i, j), i < j. Avoid full distance matrices.
    """
    fit, rows = np.asarray(fit, float), np.asarray(rows, float)
    # Center only for variance so a large offset cannot round away the mean
    # of small deviations. Keep raw coordinates for pairwise differences.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        variance = (fit - fit[0]).var(axis=0)
    variance[np.all(fit == fit[0], axis=0)] = 1
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("fit variance outside the supported floating-point range")
    # Per-column integer codes shared by fit and rows, so equal values (including
    # 0.0 and -0.0) get one code and pair matches reduce to integer membership.
    fit_codes, row_codes, sizes = [], [], []
    for a, b in zip(fit.T, rows.T):
        values, codes = np.unique(np.concatenate((a, b)), return_inverse=True)
        fit_codes.append(codes[:len(a)])
        row_codes.append(codes[len(a):])
        sizes.append(len(values))
    hits = [np.isin(r, f) for r, f in zip(row_codes, fit_codes)]
    pairs = [np.isin(row_codes[i] * sizes[j] + row_codes[j],
                     fit_codes[i] * sizes[j] + fit_codes[j])
             for i, j in combinations(range(fit.shape[1]), 2)]
    distances = [_nearest(fit[:, :-1], rows[:, :-1], variance[:-1]),
                 _nearest(fit, rows, variance)]
    if not all(np.isfinite(d).all() for d in distances):
        raise ValueError("standardized distance outside the supported floating-point range")
    return np.column_stack([rows, *hits, *distances, *pairs]).astype(float)


def audit(fit: Path, real: Path, synthetic: Path, seed: int) -> dict[str, Any]:
    """Validate CSVs, score both detectors on a shared holdout and report KS.

    Return the JSON-ready report described in docs/audit-origin.md. Reuse
    audit_synthetic validation, conditional estimates and decision rules.
    """
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    fit_rows, real_rows, synthetic_rows = (prior._load(Path(p))
                                           for p in (fit, real, synthetic))
    prior._validate(fit_rows, real_rows, synthetic_rows)
    n, width = len(real_rows), fit_rows.shape[1]
    # Fit rows are reference values only: no detector ever trains or scores on them.
    inputs = detector_inputs(fit_rows, np.vstack((real_rows, synthetic_rows)))
    labels = np.repeat([0, 1], n)
    train, test = train_test_split(np.arange(2 * n), test_size=0.5, stratify=labels,
                                   random_state=seed)
    split = prior.Split(*(inputs[part[labels[part] == label]]
                          for part in (train, test) for label in (0, 1)))
    detectors = {
        "random_forest": RandomForestClassifier(n_estimators=240, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }
    results = {name: prior.evaluate(model, split, seed) for name, model in detectors.items()}
    real_inputs, synthetic_inputs = inputs[:n], inputs[n:]
    nearest_fit_ks = {
        view: float(ks_2samp(real_inputs[:, column], synthetic_inputs[:, column]).statistic)
        for view, column in (("features", 2 * width), ("joint", 2 * width + 1))
    }
    return {
        "seed": seed,
        "n_fit": len(fit_rows),
        "n": n,
        "train_per_class": len(split.train_a),
        "test_per_class": len(split.test_a),
        "threshold": prior.THRESHOLD,
        "uncertainty": f"stratified bootstrap percentile, {prior.BOOTSTRAP} resamples, "
                       "conditional on the trained detectors",
        "detectors": results,
        **prior.decisions(list(results.values())),
        "nearest_fit_ks": nearest_fit_ks,
        "caveat": CAVEAT,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Print one JSON report or diagnose invalid input on stderr and return 2."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "real", "synthetic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(args.fit, args.real, args.synthetic, args.seed)
    except (OSError, ValueError) as exc:
        print(f"audit_origin: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
