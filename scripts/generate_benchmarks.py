"""Generate local LightGBM benchmark models and input rows under target/.

Prerequisites (loaded lazily when running generate()):
  pip install lightgbm numpy scikit-learn

Usage:
  python3 scripts/generate_benchmarks.py --output target/benchmarks

Each generated case directory contains model.txt, rows.csv and case.json
(recording both requested_leaves and actual max num_leaves in model.txt).
The benchmark harness keys compiled artifacts by model content and settings.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable

TREES = (100, 500, 2000)
LEAVES = (31, 127, 255)
FEATURES = (30, 200)

SEED = 42
SYNTHETIC_TRAIN_ROWS = 5120
SYNTHETIC_EVAL_ROWS = 256
PUBLIC_DATASET_NAME = "breast_cancer_wisconsin"
PUBLIC_TREES = 100
PUBLIC_TARGET_LEAVES = 31


@dataclass(frozen=True)
class ModelSpec:
    """Dimensions of one synthetic benchmark model."""

    trees: int
    leaves: int
    features: int


def model_grid() -> Iterable[ModelSpec]:
    """Yield every synthetic model shape exactly once."""
    for trees, leaves, features in product(TREES, LEAVES, FEATURES):
        yield ModelSpec(trees=trees, leaves=leaves, features=features)


def _load_training_deps() -> tuple[Any, Any, Any]:
    """Import LightGBM, NumPy and scikit-learn lazily with a clear diagnostic."""
    missing: list[str] = []
    try:
        import lightgbm as lgb
    except ImportError:
        lgb = None
        missing.append("lightgbm")
    try:
        import numpy as np
    except ImportError:
        np = None
        missing.append("numpy")
    try:
        from sklearn import datasets as sklearn_datasets
    except ImportError:
        sklearn_datasets = None
        missing.append("scikit-learn")

    if missing:
        packages = ", ".join(missing)
        raise RuntimeError(
            f"Missing Python packages required to generate benchmark models: {packages}. "
            "Install them (for example: pip install lightgbm numpy scikit-learn) and re-run."
        )

    return lgb, np, sklearn_datasets


def _max_leaves_in_model(model_path: Path) -> int:
    """Read the largest num_leaves value across all trees in a saved model.txt."""
    max_leaves = 0
    with model_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("num_leaves="):
                value = int(line.split("=", 1)[1].strip())
                if value > max_leaves:
                    max_leaves = value
    if max_leaves == 0:
        raise ValueError(f"no trees found in saved model {model_path}")
    return max_leaves


def _write_rows_csv(path: Path, rows: Any) -> None:
    """Write float64 evaluation rows as plain comma-separated text without a header."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(",".join(f"{float(value):.17g}" for value in row))
            handle.write("\n")


def _write_case(
    case_dir: Path,
    booster: Any,
    eval_rows: Any,
    *,
    dataset: str,
    objective: str,
    requested_leaves: int,
    features: int,
) -> dict[str, Any]:
    """Save model.txt, rows.csv and case.json for one benchmark case."""
    case_dir.mkdir(parents=True, exist_ok=True)
    model_path = case_dir / "model.txt"
    rows_path = case_dir / "rows.csv"
    meta_path = case_dir / "case.json"

    booster.save_model(str(model_path))
    _write_rows_csv(rows_path, eval_rows)

    trees = int(booster.num_trees())
    leaves = _max_leaves_in_model(model_path)
    metadata = {
        "dataset": dataset,
        "objective": objective,
        "trees": trees,
        "requested_leaves": int(requested_leaves),
        "leaves": leaves,
        "features": int(features),
        "rows": int(len(eval_rows)),
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _make_synthetic_data(np: Any, features: int) -> tuple[Any, Any, Any]:
    """Generate deterministic continuous regression data for a feature width."""
    rng = np.random.default_rng(SEED + features)
    total_rows = SYNTHETIC_TRAIN_ROWS + SYNTHETIC_EVAL_ROWS
    x = rng.standard_normal((total_rows, features), dtype=np.float64)
    weights = rng.standard_normal(features, dtype=np.float64) / (features**0.5)
    y = (
        x @ weights
        + np.sin(x[:, 0])
        + 0.5 * x[:, 1] * x[:, 2]
        + rng.normal(0.0, 0.25, size=total_rows)
    ).astype(np.float64)
    return (
        x[:SYNTHETIC_TRAIN_ROWS],
        y[:SYNTHETIC_TRAIN_ROWS],
        x[SYNTHETIC_TRAIN_ROWS:],
    )


def _generate_synthetic_case(
    output: Path,
    lgb: Any,
    spec: ModelSpec,
    x_train: Any,
    y_train: Any,
    x_eval: Any,
) -> str:
    """Train and persist one synthetic regression case from the model grid."""
    case_name = f"synthetic_t{spec.trees}_l{spec.leaves}_f{spec.features}"
    train_set = lgb.Dataset(x_train, label=y_train, free_raw_data=False)
    params = {
        "objective": "regression",
        "num_leaves": spec.leaves,
        "max_depth": -1,
        "min_data_in_leaf": 2,
        "min_gain_to_split": 0.0,
        "learning_rate": 0.05,
        "verbose": -1,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "data_random_seed": SEED,
        "force_col_wise": True,
    }
    booster = lgb.train(params, train_set, num_boost_round=spec.trees)
    _write_case(
        output / case_name,
        booster,
        x_eval,
        dataset="synthetic",
        objective="regression",
        requested_leaves=spec.leaves,
        features=spec.features,
    )
    return case_name


def _generate_public_case(
    output: Path,
    lgb: Any,
    np: Any,
    sklearn_datasets: Any,
) -> str:
    """Train and persist one public tabular workload (Breast Cancer Wisconsin)."""
    bunch = sklearn_datasets.load_breast_cancer(as_frame=False)
    x = np.asarray(bunch.data, dtype=np.float64)
    y = np.asarray(bunch.target, dtype=np.float64)

    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(x))
    split = int(len(x) * 0.8)
    train_idx = indices[:split]
    eval_idx = indices[split:]

    train_set = lgb.Dataset(x[train_idx], label=y[train_idx], free_raw_data=False)
    params = {
        "objective": "binary",
        "num_leaves": PUBLIC_TARGET_LEAVES,
        "max_depth": -1,
        "min_data_in_leaf": 5,
        "min_gain_to_split": 0.0,
        "learning_rate": 0.05,
        "verbose": -1,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "data_random_seed": SEED,
        "force_col_wise": True,
    }
    booster = lgb.train(params, train_set, num_boost_round=PUBLIC_TREES)
    _write_case(
        output / PUBLIC_DATASET_NAME,
        booster,
        x[eval_idx],
        dataset=PUBLIC_DATASET_NAME,
        objective="binary",
        requested_leaves=PUBLIC_TARGET_LEAVES,
        features=x.shape[1],
    )
    return PUBLIC_DATASET_NAME


def generate(output: Path) -> None:
    """Write the synthetic grid and one public tabular workload with model,
    input rows and case metadata for each. Load training dependencies lazily.
    """
    lgb, np, sklearn_datasets = _load_training_deps()
    output.mkdir(parents=True, exist_ok=True)

    synthetic_cache: dict[int, tuple[Any, Any, Any]] = {}
    cases: list[str] = []

    for spec in model_grid():
        if spec.features not in synthetic_cache:
            synthetic_cache[spec.features] = _make_synthetic_data(np, spec.features)
        x_train, y_train, x_eval = synthetic_cache[spec.features]
        case_name = _generate_synthetic_case(
            output, lgb, spec, x_train, y_train, x_eval
        )
        cases.append(case_name)

    cases.append(_generate_public_case(output, lgb, np, sklearn_datasets))

    manifest_path = output / "manifest.json"
    manifest_path.write_text(
        json.dumps({"cases": cases}, indent=2) + "\n",
        encoding="utf-8",
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate local LightGBM benchmark models and evaluation rows."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("target/benchmarks"),
        help="Directory where generated benchmark cases are written.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    generate(args.output)
