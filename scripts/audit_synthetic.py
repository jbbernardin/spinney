"""Independent tabular fidelity audit. See docs/audit-synthetic.md."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, TypedDict

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, rankdata
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESHOLD = 0.55
BOOTSTRAP = 2000
# Upper bound on sampled scores held at once while bootstrapping.
BATCH_SCORES = 1 << 22
SHUFFLED_NOTE = ("Shuffled control intervals treat both classes as independent, but "
                 "the shuffled rows are permutations of the same real rows. They are "
                 "descriptive only and never affect screen or equivalent.")
CAVEAT = ("Passing cannot prove indistinguishability or privacy. It only means "
          "these detectors, at this sample size, found no gap beyond the margin.")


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


def _auc(negative: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUC along the last axis, counting ties as one half."""
    ranks = rankdata(np.concatenate((negative, positive), axis=-1), axis=-1)
    n, m = negative.shape[-1], positive.shape[-1]
    return (ranks[..., n:].sum(axis=-1) - m * (m + 1) / 2) / (n * m)


def estimate(negative: np.ndarray, positive: np.ndarray, seed: int) -> Estimate:
    """Held-out AUC with a stratified bootstrap percentile 95% interval.

    Each class is resampled with replacement independently of the other, which
    assumes the two score sets are independent samples. Replicates run in
    batches so working memory stays near ``BATCH_SCORES`` scores, and only the
    scalar AUCs are kept.
    """
    negative, positive = np.asarray(negative, float), np.asarray(positive, float)
    auc = float(_auc(negative, positive))
    rng = np.random.default_rng(seed)
    n, m = len(negative), len(positive)
    batch = max(1, BATCH_SCORES // (n + m))
    replicates = []
    for start in range(0, BOOTSTRAP, batch):
        size = min(batch, BOOTSTRAP - start)
        neg = negative[rng.integers(n, size=(size, n))]
        pos = positive[rng.integers(m, size=(size, m))]
        replicates.append(_auc(neg, pos))
    low, high = np.percentile(np.concatenate(replicates), [2.5, 97.5])
    return Estimate(auc=auc, folded=max(auc, 1 - auc), ci95=[float(low), float(high)])


def evaluate(model: BaseEstimator, split: Split, seed: int) -> Estimate:
    """Fit an unfitted detector on training rows only and score the test rows."""
    x = np.vstack((split.train_a, split.train_b))
    y = np.repeat([0, 1], [len(split.train_a), len(split.train_b)])
    model.fit(x, y)
    # Margins avoid ties from saturated probabilities where a detector has them.
    score = getattr(model, "decision_function", None)
    if score is None:
        def score(rows):
            return model.predict_proba(rows)[:, 1]
    return estimate(score(split.test_a), score(split.test_b), seed)


def decisions(results: Sequence[Estimate]) -> dict[str, bool]:
    """Return screen and equivalent flags across all primary estimates."""
    screen = all(r["folded"] <= THRESHOLD for r in results)
    inside = all(1 - THRESHOLD <= r["ci95"][0] and r["ci95"][1] <= THRESHOLD
                 for r in results)
    return {"screen": screen, "equivalent": screen and inside}


def _detectors(seed: int) -> dict[str, BaseEstimator]:
    """Unfitted detectors, freshly cloned for each comparison and view."""
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "random_forest": RandomForestClassifier(random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def _compare(split: Split, seed: int) -> dict[str, Any]:
    """Run every detector on the joint rows and on the features alone."""
    views = {
        "features": Split(*(block[:, :-1] for block in vars(split).values())),
        "joint": split,
    }
    report: dict[str, Any] = {
        "train_per_class": len(split.train_a),
        "test_per_class": len(split.test_a),
    }
    for name, view in views.items():
        report[name] = {key: evaluate(clone(model), view, seed)
                        for key, model in _detectors(seed).items()}
    return report


def _shuffle_columns(rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute each column independently, keeping marginals but not dependence."""
    return np.column_stack([rng.permutation(column) for column in rows.T])


def _load(path: Path) -> np.ndarray:
    """Read a headerless numeric CSV as a finite two-dimensional float array."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2, dtype=float)
    if rows.size == 0:
        raise ValueError(f"{path}: no rows")
    if not np.isfinite(rows).all():
        raise ValueError(f"{path}: values must be finite")
    return rows


def _validate(fit: np.ndarray, real: np.ndarray, synthetic: np.ndarray) -> None:
    """Reject shapes the audit cannot split honestly and feature overlaps."""
    if not fit.shape[1] == real.shape[1] == synthetic.shape[1] >= 2:
        raise ValueError("all files need the same columns: features then one target")
    if len(real) != len(synthetic):
        raise ValueError("real and synthetic need the same number of rows")
    if len(real) < 4 or len(real) % 2:
        raise ValueError("real and synthetic need an even row count of at least 4")
    features = np.vstack((fit, real, synthetic))[:, :-1]
    if len(np.unique(features, axis=0)) != len(features):
        raise ValueError("feature tuples must be unique within and across files")


def audit(fit: Path, real: Path, synthetic: Path, seed: int) -> dict[str, Any]:
    """Validate CSVs or raise ValueError, then return the JSON-ready report."""
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be between 0 and 4294967295")
    fit_rows, real_rows, synthetic_rows = (_load(Path(p)) for p in (fit, real, synthetic))
    _validate(fit_rows, real_rows, synthetic_rows)
    n = len(real_rows)
    half, quarter = n // 2, n // 4
    rng = np.random.default_rng(seed)
    # Independent random partitions, drawn before any learning or scaling.
    real_perm = real_rows[rng.permutation(n)]
    synthetic_perm = synthetic_rows[rng.permutation(n)]
    real_train, real_test = real_perm[:half], real_perm[half:]

    primary = _compare(Split(real_train, synthetic_perm[:half],
                             real_test, synthetic_perm[half:]), seed)
    groups = [real_perm[i * quarter:(i + 1) * quarter] for i in range(4)]
    real_vs_real = _compare(Split(*groups), seed)
    # Each shuffled half reuses its own real rows, so its intervals are only
    # descriptive (see SHUFFLED_NOTE).
    shuffled = _compare(Split(real_train, _shuffle_columns(real_train, rng),
                              real_test, _shuffle_columns(real_test, rng)), seed)

    votes = [primary[view][model] for view in ("features", "joint")
             for model in _detectors(seed)]
    return {
        "seed": seed,
        "n": n,
        "threshold": THRESHOLD,
        "uncertainty": f"stratified bootstrap percentile, {BOOTSTRAP} resamples, "
                       "conditional on the trained detectors",
        "primary": primary,
        "real_vs_real": real_vs_real,
        "shuffled": shuffled,
        "shuffled_note": SHUFFLED_NOTE,
        "diagnostics": _diagnostics(fit_rows, real_rows, synthetic_rows),
        **decisions(votes),
        "caveat": CAVEAT,
    }


def _diagnostics(fit: np.ndarray, real: np.ndarray, synthetic: np.ndarray) -> dict[str, Any]:
    """Descriptive comparisons that never vote. Only these use the fit rows."""
    # Decimal constants can have a nonzero computed variance from rounding.
    valid = (real != real[0]).any(axis=0) & (synthetic != synthetic[0]).any(axis=0)
    defined = np.empty(0)
    if valid.sum() >= 2:
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.corrcoef(real[:, valid], rowvar=False)
            b = np.corrcoef(synthetic[:, valid], rowvar=False)
        pairs = np.abs(a - b)[np.triu_indices(len(a), k=1)]
        defined = pairs[np.isfinite(pairs)]
    tree = cKDTree(fit[:, :-1])
    return {
        "ks": [float(ks_2samp(a, b).statistic) for a, b in zip(real.T, synthetic.T)],
        "max_correlation_difference": float(defined.max()) if defined.size else None,
        "nearest_fit": {name: float(np.median(tree.query(rows[:, :-1])[0]))
                        for name, rows in (("real", real), ("synthetic", synthetic))},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Read CLI options, print one JSON report or diagnose errors on stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "real", "synthetic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(args.fit, args.real, args.synthetic, args.seed)
    except (OSError, ValueError) as exc:
        print(f"audit_synthetic: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
