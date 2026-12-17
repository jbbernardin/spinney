# LightGBM Text Model Format Specification (v4.6.0)

This document records the LightGBM text model (`model.txt` from `save_model`)
format notes verified against upstream LightGBM v4.6.0 source code and checked
against the reference fixtures under `tests/fixtures/`.

If this specification ever conflicts with official LightGBM behavior, LightGBM
is the source of truth.

## Upstream Source References (LightGBM v4.6.0)

- `src/boosting/gbdt_model_text.cpp` (`GBDT::SaveModelToString`, `GBDT::LoadModelFromString`)
- `src/boosting/gbdt_prediction.cpp` (`GBDT::PredictRaw`, `GBDT::Predict`)
- `src/boosting/gbdt.cpp` (`GBDT::TrainOneIter`, `GBDT::BoostFromAverage`)
- `src/io/tree.cpp` (`Tree::ToString`, `Tree::Tree`)
- `include/LightGBM/tree.h` (`Tree::GetLeaf`, `Tree::NumericalDecision`, `Tree::IsZero`, `Tree::Predict`, `Tree::Shrinkage`, `Tree::AddBias`, `Tree::AsConstantTree`, `kCategoricalMask`, `kDefaultLeftMask`, `GetDecisionType`, `GetMissingType`)
- `include/LightGBM/bin.h` (`enum MissingType`)
- `include/LightGBM/meta.h` (`kZeroThreshold`)
- `include/LightGBM/utils/common.h` (`CommonC::ArrayToString`)
- `src/objective/binary_objective.hpp` (`BinaryLogloss::ToString`, `BinaryLogloss::ConvertOutput`)
- `src/objective/regression_objective.hpp` (`RegressionL2loss::ToString`, `RegressionL2loss::ConvertOutput`)
- `python-package/lightgbm/engine.py` (`train`)

## 1. File Structure and Header

Verified against `GBDT::SaveModelToString` and `GBDT::LoadModelFromString` in
`src/boosting/gbdt_model_text.cpp`:

1. The file begins with the bare line `tree` followed by `version=v4` (older
   models may use `v3`; `LoadModelFromString` reads key-value header lines
   until the first `Tree=` line).
2. Standard header fields emitted by `SaveModelToString`:
   - `num_class=<int>`: number of classes. Only `1` is in scope for v0.1; reject
     anything else at load time.
   - `num_tree_per_iteration=<int>`: trees per boosting iteration (defaults to
     `num_class` if omitted in `LoadModelFromString`). Only `1` is in scope for
     v0.1; reject anything else at load time.
   - `label_index=<int>`: label column index (present in saved models, not used
     during inference).
   - `max_feature_idx=<int>`: highest 0-based feature index, so the expected
     feature count is `max_feature_idx + 1`.
   - `objective=<spec>`: objective string (see Section 6).
   - Optional bare key `average_output` (no `=` sign): indicates predictions
     are divided by the number of iterations before applying the objective
     transform (`GBDT::Predict`). Out of scope for v0.1; reject at load time.
   - `feature_names=<name0> <name1> ...`: space-separated list of
     `max_feature_idx + 1` names. Note that `LoadModelFromString` allows `=`
     inside `feature_names` values by taking the substring after
     `feature_names=`.
   - Optional `monotone_constraints=<v0> <v1> ...`: space-separated list of
     `max_feature_idx + 1` integers when present.
   - `feature_infos=<info0> <info1> ...`: space-separated list of
     `max_feature_idx + 1` feature metadata entries (e.g. `[min:max]` or
     `none`).
   - `tree_sizes=<sz0> <sz1> ...`: byte sizes of each serialized `Tree=N`
     block.
3. After a blank line, `Tree=N` blocks appear in order (`Tree=0`, `Tree=1`,
   ...), followed by `end of trees` and trailing metadata sections
   (`feature_importances:`, `parameters:` ... `end of parameters`, optional
   `parser:` ... `end of parser`, and optional `pandas_categorical:...`).

## 2. Tree Blocks and Array Lengths

Verified against `Tree::ToString` and `Tree::Tree` in `src/io/tree.cpp`,
`CommonC::ArrayToString` in `include/LightGBM/utils/common.h`, and
`GBDT::PredictRaw` in `src/boosting/gbdt_prediction.cpp`:

- Each tree block starts with `Tree=N` and contains `key=value` lines until a
  blank line.
- Scalar fields:
  - `num_leaves=L` (required, `L >= 1`).
  - `num_cat=C` is required. [LightGBM's tree reader](https://github.com/microsoft/LightGBM/blob/v4.6.0/src/io/tree.cpp#L711-L715)
    calls `Log::Fatal` if the key is absent. Spinney supports only `0` and
    rejects categorical splits at load time, including trees with
    `cat_boundaries` or `cat_threshold` fields.
  - `is_linear=0|1` (optional in `Tree::Tree`, defaults to `0`). Only `0` is
    in scope; reject `is_linear != 0` at load time.
  - `shrinkage=<float>` (optional in `Tree::Tree`, defaults to `1.0`).
- Array lengths for `num_leaves = L`:
  - Internal node arrays (`split_feature`, `split_gain`, `threshold`,
    `decision_type`, `left_child`, `right_child`, `internal_value`,
    `internal_weight`, `internal_count`) have `L - 1` space-separated entries.
    For `L > 1`, `left_child`, `right_child`, `split_feature`, and `threshold`
    are required by `Tree::Tree`; `decision_type` defaults to all zeros if
    omitted; `split_gain` and `internal_*` are non-inference metadata and
    optional in `Tree::Tree`.
  - Leaf arrays:
    - `leaf_value` (required) has `L` entries (serialized at `:.17g`
      precision).
    - `leaf_count` (optional in `Tree::Tree`) has `L` entries when emitted.
    - For `L > 1`, `leaf_weight` has `L` entries. For `L = 1`, it may be
      empty or contain one entry (see Section 3).
- Shrinkage and initial score:
  - During training, LightGBM applies `Tree::Shrinkage` and `Tree::AddBias`
    directly to `leaf_value_`.
  - Therefore `shrinkage` and the `boost_from_average` initial score are
    already baked into `leaf_value`.
  - Raw prediction (`GBDT::PredictRaw`) initializes the accumulator to `0.0`
    and sums `tree.predict(row)` (`leaf_value[leaf]`) as `f64` (`double`) in
    tree order without multiplying by `shrinkage`.

## 3. Single-Leaf Trees (`num_leaves=1`) and `leaf_weight=` Exception

Verified against `Tree::ToString` and `Tree::Tree` in `src/io/tree.cpp`,
`Tree::Predict` and `Tree::AsConstantTree` in `include/LightGBM/tree.h`,
`CommonC::ArrayToString` in `include/LightGBM/utils/common.h`,
`python-package/lightgbm/engine.py`, and `tests/fixtures/single_leaf/model.txt`:

- When `num_leaves=1` and `is_linear=0`:
  - `Tree::ToString` still emits all split and internal keys with empty values:
    `split_feature=`, `split_gain=`, `threshold=`, `decision_type=`,
    `left_child=`, `right_child=`, `internal_value=`, `internal_weight=`, and
    `internal_count=`.
  - In `Tree::Tree(const char* str, size_t* used_len)`, LightGBM parses
    `num_leaves`, `num_cat`, `leaf_value`, `shrinkage`, `is_linear`, and
    `leaf_count`, and then returns early on `if ((num_leaves_ <= 1) && !is_linear_) return;`
    before reading `leaf_weight`.
  - By default (`keep_training_booster=False`), Python's `lgb.train()` calls
    `booster.model_from_string(booster.model_to_string()).free_dataset()`
    before returning. On a single-leaf tree, that reload leaves `leaf_weight_`
    as an empty vector. When `Tree::ToString` later writes `model.txt`,
    `CommonC::ArrayToString<true>(leaf_weight_, num_leaves_)` returns `""`
    whenever `arr.empty() || n == 0`, producing `leaf_weight=` with an empty
    value (observed in `tests/fixtures/single_leaf/model.txt`).
  - Conversely, a single-leaf tree saved without reloading has
    `leaf_weight_[0] = 0.0`, producing `leaf_weight=0`.
  - Parsers must therefore allow `leaf_weight=` to be empty (or have 1 entry)
    when `num_leaves=1`, and rely only on `leaf_value` (which has 1 entry) for
    prediction.
  - `Tree::Predict` returns `leaf_value[0]` directly without consulting any
    feature values (including NaN or infinity). In
    `tests/fixtures/single_leaf/model.txt`, `leaf_value=3.25` with
    `shrinkage=1` holds the `boost_from_average` initial score.

## 4. Traversal and Leaf Indexing

Verified against `Tree::GetLeaf` and `Tree::NumericalDecision` in
`include/LightGBM/tree.h`:

- Traversal starts at node index `0`.
- While `node >= 0`, read `fval = feature_values[split_feature[node]]` and
  select either `left_child[node]` or `right_child[node]`.
- A negative child index encodes a leaf; its 0-based index into `leaf_value` is
  `~child` (bitwise NOT: `-1 -> 0`, `-2 -> 1`, ..., `-L -> L - 1`).
- For non-missing numerical inputs, go left when `fval <= threshold[node]`
  (comparing `f64` input against `f64` threshold) and right otherwise.

## 5. `decision_type` Bit Layout and Missing-Value Handling

Verified against `include/LightGBM/tree.h` (`kCategoricalMask`,
`kDefaultLeftMask`, `GetDecisionType`, `GetMissingType`, `Tree::IsZero`,
`Tree::NumericalDecision`), `include/LightGBM/bin.h` (`enum MissingType`), and
`include/LightGBM/meta.h` (`kZeroThreshold`):

- Each `decision_type` entry is an `int8_t` serialized as a base-10 integer:
  - Bit 0 (`kCategoricalMask = 1`): `(dt & 1) != 0` indicates a categorical
    split. Out of scope for v0.1; reject at load time.
  - Bit 1 (`kDefaultLeftMask = 2`): `(dt & 2) != 0` means missing values go to
    `left_child`; otherwise they go to `right_child`.
  - Bits 2 to 3 (`(dt >> 2) & 3`): `MissingType`:
    - `0`: `MissingType::None`
    - `1`: `MissingType::Zero`
    - `2`: `MissingType::NaN`
    - `3`: unused by LightGBM; reject at load time if encountered.
  - Higher bits (bits 4 to 7) are unused for numerical splits in v4.6.0.
  - Observed numerical `decision_type` values across `tests/fixtures/`:
    - `2`: `None`, default-left (`regression_basic`, `binary_basic`, `leaves_255`)
    - `4`: `Zero`, default-right (`missing_zero`)
    - `6`: `Zero`, default-left (`missing_zero`)
    - `8`: `NaN`, default-right (`missing_nan`)
    - `10`: `NaN`, default-left (`missing_nan`)
    - `0` (`None`, default-right) is also valid.
- Exact `Tree::NumericalDecision(double fval, int node)` evaluation order:
  1. If `fval.is_nan()` and `missing_type != MissingType::NaN`, replace `fval`
     with `0.0` before any further check.
  2. Missing check:
     - If `missing_type == MissingType::None`: never takes the missing branch
       (`kDefaultLeftMask` is unused); NaN was mapped to `0.0` in step 1 and
       compares normally against `threshold[node]`.
     - If `missing_type == MissingType::Zero`: LightGBM defines
       `const double kZeroThreshold = 1e-35f;` (the `f32` literal `1e-35_f32`
       widened to `f64`, exact value `1.0000000180025095e-35`) and
       `IsZero(fval)` returns `fval >= -kZeroThreshold && fval <= kZeroThreshold`.
       Both NaN (mapped to `0.0` in step 1) and values satisfying `IsZero(fval)`
       follow `kDefaultLeftMask`.
     - If `missing_type == MissingType::NaN`: only `fval.is_nan()` follows
       `kDefaultLeftMask`.
  3. Otherwise compare `fval <= threshold[node]` (left if true, right if
     false).

## 6. Objectives

Verified against `GBDT::SaveModelToString` (`src/boosting/gbdt_model_text.cpp`),
`BinaryLogloss::ToString` / `BinaryLogloss::ConvertOutput`
(`src/objective/binary_objective.hpp`), and `RegressionL2loss::ToString` /
`RegressionL2loss::ConvertOutput` (`src/objective/regression_objective.hpp`):

- Regression (identity):
  - Serialized as `objective=regression`.
  - Transformed output equals raw score `x`.
  - Note that `reg_sqrt` serializes as `objective=regression sqrt`; reject
    `regression sqrt` and all non-identity regression variants at load time.
- Binary (sigmoid):
  - Serialized with the sigmoid scale inline on the `objective=` line:
    `objective=binary sigmoid:<value>` (e.g. `objective=binary sigmoid:1` in
    `tests/fixtures/binary_basic/model.txt` and
    `objective=binary sigmoid:0.5` in `tests/fixtures/missing_zero/model.txt`),
    not as a separate header key.
  - Transformed output is `1.0 / (1.0 + (-sigmoid * x).exp())`.
- Reject missing `objective=` (custom objective) and all other objectives
  (multiclass, ranking, lambdarank, xentropy, poisson, tweedie, huber,
  regression_l1, etc.) at load time.
