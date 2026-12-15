# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "lightgbm==4.6.0",
#   "numpy==2.5.5",
#   "scipy==1.18.1",
# ]
# ///
"""Generate the small LightGBM reference corpus with pinned LightGBM 4.6.0 and NumPy.

For each named case, write model.txt (Booster.save_model), inputs.csv
(one row per prediction, in model feature order), raw.csv and transformed.csv
(one score per line). CSV files are headerless, comma-separated and round-trip
float64 values. Use nan, inf and -inf for nonfinite inputs.

Regeneration must reproduce the checked-in files. Include regression and
binary splits, a constant tree and a 255-leaf tree. Exercise NaN at splits
of all three missing types, zero at a Zero split, both infinities and exact
threshold equality.

Verified LightGBM v4.6.0 text-model behaviors covered by this corpus (see
docs/lightgbm-format.md for the full upstream-verified specification):
- Single-leaf trees (num_leaves=1) still emit split_feature=, split_gain=,
  threshold=, decision_type=, left_child=, right_child=, and internal_*= with
  empty values; leaf_weight= is also empty after reload (as in
  tests/fixtures/single_leaf/model.txt) because Tree::Tree returns early before
  reading leaf_weight when num_leaves <= 1 && !is_linear. leaf_value already
  holds the boost_from_average init score with shrinkage applied
  (src/io/tree.cpp, include/LightGBM/tree.h, python-package/lightgbm/engine.py).
- Binary sigmoid is inline on the objective line (e.g.
  "objective=binary sigmoid:0.5"), not a separate key
  (src/boosting/gbdt_model_text.cpp, src/objective/binary_objective.hpp).
- decision_type uses kCategoricalMask=1 (bit 0), kDefaultLeftMask=2 (bit 1),
  and MissingType=(dt >> 2) & 3 (0=None, 1=Zero, 2=NaN), yielding values
  2, 4, 6, 8, and 10 across these numerical fixtures
  (include/LightGBM/tree.h, include/LightGBM/bin.h).
- Missing Zero checks the double range [-kZeroThreshold, kZeroThreshold]
  with kZeroThreshold=1e-35f widened to double, after mapping NaN to 0.0
  for every missing type except NaN; numerical splits compare double input
  <= double threshold (include/LightGBM/meta.h, include/LightGBM/tree.h).

Usage and verification:
- On macOS, install the OpenMP runtime with `brew install libomp`.
- CI runs the fixture contract on macOS with Python 3.13 and OpenMP.
  Both commands use the dependency versions declared above. Other platforms
  may produce different bytes when retraining due to host math libraries.
- Refresh fixtures:
    uv run --python 3.13 --script scripts/generate_fixtures.py
- Verify fixture freshness, bit-exact raw predictions, and case coverage:
    uv run --python 3.13 --with-requirements scripts/generate_fixtures.py python -B -m unittest discover -s tests -p 'test_generate_fixtures.py' -v
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# LightGBM's meta.h defines: const double kZeroThreshold = 1e-35f;
ZERO_THRESHOLD = float(np.float32(1e-35))


def _base_params(seed: int) -> dict[str, object]:
    """Return deterministic single-threaded LightGBM training parameters."""
    return {
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
        "verbose": -1,
    }


def _format_float(value: float) -> str:
    """Format a float64 with lossless round-trip decimal representation."""
    val = float(value)
    if np.isnan(val):
        return "nan"
    if np.isposinf(val):
        return "inf"
    if np.isneginf(val):
        return "-inf"
    return repr(val)


def _write_csv(path: Path, array: np.ndarray) -> None:
    """Write a 1D or 2D float64 array as headerless comma-separated lines."""
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim == 1:
        lines = [_format_float(v) for v in arr]
    elif arr.ndim == 2:
        lines = [",".join(_format_float(v) for v in row) for row in arr]
    else:
        raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _root_splits(model: lgb.Booster) -> list[dict[str, object]]:
    """Return the root split dicts for all non-constant trees in model."""
    roots: list[dict[str, object]] = []
    for tree in model.dump_model()["tree_info"]:
        root = tree["tree_structure"]
        if "split_index" in root:
            roots.append(root)
    return roots


def _threshold_rows(
    model: lgb.Booster,
    base_row: np.ndarray,
    limit: int = 2,
) -> list[np.ndarray]:
    """Build rows exercising exact thresholds and 1-ULP neighbors on root splits."""
    rows: list[np.ndarray] = []
    seen: set[tuple[int, float]] = set()
    # Each case probes at most two distinct roots to keep the corpus small.
    # Roots are always reached. A deeper probe would also need to satisfy
    # every ancestor split, even when an ancestor uses the same feature.
    for split in _root_splits(model):
        feat = int(split["split_feature"])
        thresh = float(split["threshold"])
        key = (feat, thresh)
        if key in seen:
            continue
        seen.add(key)
        for val in (
            thresh,
            float(np.nextafter(thresh, -np.inf)),
            float(np.nextafter(thresh, np.inf)),
        ):
            row = base_row.copy()
            row[feat] = val
            rows.append(row)
        if len(seen) >= limit:
            break
    return rows


def _write_case(
    output_dir: Path,
    name: str,
    model: lgb.Booster,
    build_inputs,
) -> None:
    """Save model.txt, reload it, build inputs, and save predictions."""
    case_dir = output_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)

    model_path = case_dir / "model.txt"
    model.save_model(str(model_path))

    # Reload from model.txt so thresholds and predictions match the saved artifact.
    reloaded = lgb.Booster(model_file=str(model_path))
    inputs = np.asarray(build_inputs(reloaded), dtype=np.float64)
    if inputs.ndim != 2 or inputs.shape[1] != reloaded.num_feature():
        raise ValueError(
            f"Case {name}: invalid input shape {inputs.shape} for "
            f"{reloaded.num_feature()} features"
        )

    inputs_path = case_dir / "inputs.csv"
    _write_csv(inputs_path, inputs)
    loaded_inputs = np.loadtxt(inputs_path, delimiter=",", ndmin=2)

    raw = reloaded.predict(loaded_inputs, raw_score=True, num_threads=1)
    transformed = reloaded.predict(loaded_inputs, raw_score=False, num_threads=1)

    _write_csv(case_dir / "raw.csv", raw)
    _write_csv(case_dir / "transformed.csv", transformed)


def _case_regression_basic(output_dir: Path) -> None:
    rng = np.random.default_rng(101)
    x_train = rng.uniform(-5.0, 5.0, size=(200, 4))
    y_train = (
        2.0 * x_train[:, 0]
        - 1.5 * x_train[:, 1]
        + 0.7 * x_train[:, 2] * x_train[:, 3]
        - 0.3 * x_train[:, 0] ** 2
    )
    params = {
        **_base_params(101),
        "objective": "regression",
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "use_missing": False,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=5,
    )

    def build_inputs(reloaded: lgb.Booster) -> np.ndarray:
        eval_rng = np.random.default_rng(201)
        normal = eval_rng.uniform(-5.0, 5.0, size=(6, 4))
        edge = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [-0.0, -0.0, -0.0, -0.0],
                [np.nan, np.nan, np.nan, np.nan],
                [np.inf, np.inf, np.inf, np.inf],
                [-np.inf, -np.inf, -np.inf, -np.inf],
                [np.nan, np.inf, -np.inf, 0.0],
            ],
            dtype=np.float64,
        )
        thresh_rows = _threshold_rows(reloaded, normal[0], limit=2)
        return np.vstack([normal, edge, np.array(thresh_rows, dtype=np.float64)])

    _write_case(output_dir, "regression_basic", model, build_inputs)


def _case_binary_basic(output_dir: Path) -> None:
    rng = np.random.default_rng(102)
    x_train = rng.uniform(-5.0, 5.0, size=(240, 4))
    logits = (
        1.4 * x_train[:, 0]
        - 1.1 * x_train[:, 1]
        + 0.6 * x_train[:, 2]
        - 0.4 * x_train[:, 3]
    )
    y_train = (logits > 0.0).astype(np.float64)
    params = {
        **_base_params(102),
        "objective": "binary",
        "sigmoid": 1.0,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "use_missing": False,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=5,
    )

    def build_inputs(reloaded: lgb.Booster) -> np.ndarray:
        eval_rng = np.random.default_rng(202)
        normal = eval_rng.uniform(-5.0, 5.0, size=(6, 4))
        edge = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
                [np.inf, np.inf, np.inf, np.inf],
                [-np.inf, -np.inf, -np.inf, -np.inf],
                [-np.inf, np.nan, np.inf, 1.25],
            ],
            dtype=np.float64,
        )
        thresh_rows = _threshold_rows(reloaded, normal[0], limit=2)
        return np.vstack([normal, edge, np.array(thresh_rows, dtype=np.float64)])

    _write_case(output_dir, "binary_basic", model, build_inputs)


def _case_single_leaf(output_dir: Path) -> None:
    x_train = np.array(
        [
            [-2.0, 0.0, 1.0],
            [-1.0, 1.0, 2.0],
            [0.0, 2.0, 3.0],
            [1.0, 3.0, 4.0],
            [2.0, 4.0, 5.0],
        ],
        dtype=np.float64,
    )
    y_train = np.full(len(x_train), 3.25, dtype=np.float64)
    params = {
        **_base_params(103),
        "objective": "regression",
        "num_leaves": 2,
        "min_data_in_leaf": 10,
        "learning_rate": 0.1,
        "use_missing": False,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=1,
    )

    def build_inputs(_reloaded: lgb.Booster) -> np.ndarray:
        return np.array(
            [
                [-1.5, 0.5, 2.5],
                [0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan],
                [np.inf, -np.inf, 0.0],
            ],
            dtype=np.float64,
        )

    _write_case(output_dir, "single_leaf", model, build_inputs)


def _case_missing_zero(output_dir: Path) -> None:
    rng = np.random.default_rng(104)
    x_train = rng.uniform(-5.0, 5.0, size=(400, 4))
    mask0 = rng.random(400) < 0.25
    mask1 = rng.random(400) < 0.25
    mask2 = rng.random(400) < 0.25
    mask3 = rng.random(400) < 0.25
    x_train[mask0, 0] = 0.0
    x_train[mask1, 1] = 0.0
    x_train[mask2, 2] = 0.0
    x_train[mask3, 3] = 0.0

    logits = (
        1.5 * x_train[:, 0]
        - 1.5 * x_train[:, 1]
        + 0.9 * x_train[:, 2]
        - 0.7 * x_train[:, 3]
    )
    logits[mask0] -= 4.0
    logits[mask1] += 4.0
    logits[mask2] += 3.0
    logits[mask3] -= 3.0
    y_train = (logits > 0.0).astype(np.float64)

    params = {
        **_base_params(104),
        "objective": "binary",
        "sigmoid": 0.5,
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "use_missing": True,
        "zero_as_missing": True,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=6,
    )

    def build_inputs(reloaded: lgb.Booster) -> np.ndarray:
        eval_rng = np.random.default_rng(204)
        normal = eval_rng.uniform(-5.0, 5.0, size=(5, 4))
        just_inside_f32 = 1.00000001e-35
        just_outside_f32 = float(np.nextafter(ZERO_THRESHOLD, np.inf))
        edge = np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [-0.0, -0.0, -0.0, -0.0],
                [np.nan, np.nan, np.nan, np.nan],
                [ZERO_THRESHOLD, -ZERO_THRESHOLD, ZERO_THRESHOLD, -ZERO_THRESHOLD],
                [just_inside_f32, -just_inside_f32, just_inside_f32, -just_inside_f32],
                [just_outside_f32, -just_outside_f32, just_outside_f32, -just_outside_f32],
                [np.inf, np.inf, np.inf, np.inf],
                [-np.inf, -np.inf, -np.inf, -np.inf],
                [0.0, 2.5, np.nan, -2.5],
                [2.5, 0.0, -2.5, np.nan],
            ],
            dtype=np.float64,
        )
        thresh_rows = _threshold_rows(reloaded, normal[0], limit=2)
        return np.vstack([normal, edge, np.array(thresh_rows, dtype=np.float64)])

    _write_case(output_dir, "missing_zero", model, build_inputs)


def _case_missing_nan(output_dir: Path) -> None:
    rng = np.random.default_rng(105)
    x_train = rng.uniform(-5.0, 5.0, size=(400, 4))
    for col in range(4):
        x_train[rng.random(400) < 0.25, col] = np.nan

    y_train = (
        np.where(np.isnan(x_train[:, 0]), -10.0, 2.0 * x_train[:, 0])
        + np.where(np.isnan(x_train[:, 1]), 10.0, 2.0 * x_train[:, 1])
        + np.where(np.isnan(x_train[:, 2]), 6.0, -1.2 * x_train[:, 2])
        + np.where(np.isnan(x_train[:, 3]), -6.0, -1.2 * x_train[:, 3])
    )

    params = {
        **_base_params(105),
        "objective": "regression",
        "num_leaves": 7,
        "min_data_in_leaf": 5,
        "learning_rate": 0.2,
        "use_missing": True,
        "zero_as_missing": False,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=6,
    )

    def build_inputs(reloaded: lgb.Booster) -> np.ndarray:
        eval_rng = np.random.default_rng(205)
        normal = eval_rng.uniform(-5.0, 5.0, size=(5, 4))
        edge = np.array(
            [
                [np.nan, np.nan, np.nan, np.nan],
                [np.nan, 1.0, -1.0, 0.5],
                [1.0, np.nan, 0.5, -1.0],
                [0.0, 0.0, 0.0, 0.0],
                [-0.0, -0.0, -0.0, -0.0],
                [np.inf, np.inf, np.inf, np.inf],
                [-np.inf, -np.inf, -np.inf, -np.inf],
            ],
            dtype=np.float64,
        )
        thresh_rows = _threshold_rows(reloaded, normal[0], limit=2)
        return np.vstack([normal, edge, np.array(thresh_rows, dtype=np.float64)])

    _write_case(output_dir, "missing_nan", model, build_inputs)


def _case_leaves_255(output_dir: Path) -> None:
    rng = np.random.default_rng(106)
    x_train = rng.uniform(-10.0, 10.0, size=(600, 6))
    y_train = (
        np.sin(x_train[:, 0]) * x_train[:, 1]
        + np.cos(x_train[:, 2]) * x_train[:, 3]
        + 0.3 * x_train[:, 4] ** 2
        - x_train[:, 5]
    )
    params = {
        **_base_params(106),
        "objective": "regression",
        "num_leaves": 255,
        "min_data_in_leaf": 1,
        "min_sum_hessian_in_leaf": 0.0,
        "min_gain_to_split": 0.0,
        "learning_rate": 0.1,
        "use_missing": False,
    }
    model = lgb.train(
        params,
        lgb.Dataset(x_train, label=y_train),
        num_boost_round=2,
    )

    def build_inputs(reloaded: lgb.Booster) -> np.ndarray:
        # Pick training rows spanning all four 64-leaf LightGBM index ranges
        # (0..254) in tree 0 so leaves above 128 are guaranteed to be exercised.
        train_leaves = reloaded.predict(x_train, pred_leaf=True, num_threads=1)[:, 0]
        selected: list[np.ndarray] = []
        for low, high in [(0, 64), (64, 128), (128, 192), (192, 255)]:
            indices = np.flatnonzero((train_leaves >= low) & (train_leaves < high))
            if len(indices) == 0:
                raise AssertionError(
                    f"leaves_255: no training rows landed in LightGBM leaf range [{low}, {high})"
                )
            for idx in indices[:3]:
                selected.append(x_train[idx])
        edge = [
            np.zeros(6, dtype=np.float64),
            np.full(6, np.nan, dtype=np.float64),
            np.full(6, np.inf, dtype=np.float64),
            np.full(6, -np.inf, dtype=np.float64),
        ]
        thresh_rows = _threshold_rows(reloaded, selected[0], limit=2)
        return np.vstack([selected, edge, thresh_rows])

    _write_case(output_dir, "leaves_255", model, build_inputs)


def generate_fixtures(output_dir: Path = FIXTURES) -> None:
    """Train small models and write cases and official predictions under output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _case_regression_basic(output_dir)
    _case_binary_basic(output_dir)
    _case_single_leaf(output_dir)
    _case_missing_zero(output_dir)
    _case_missing_nan(output_dir)
    _case_leaves_255(output_dir)


if __name__ == "__main__":
    generate_fixtures()
