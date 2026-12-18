# Fit-aware origin stress test

Run with NumPy, SciPy and scikit-learn from the repository root.

```sh
python -B scripts/audit_origin.py --fit fit.csv --real holdout.csv --synthetic sample.csv --seed 17
```

Follow the [independent audit](audit-synthetic.md) CSV, seed and uniqueness
rules. Reserve the real holdout before fitting or tuning the generator.
Fit rows supply reference values only. For each real or synthetic row,
use the raw values, exact fit membership by column, nearest fit distances
with and without the target, and exact same-row matches for every column
pair. Distances are SciPy `cdist` standardized Euclidean (`seuclidean`)
with fit population variances, using variance one for constant columns.
Subtracting the first fit row before computing variance preserves small
deviations around large offsets. The distance search uses the original
coordinates and takes pairwise differences before scaling. Each query
chunk stores at most 2^20 distances (8 MiB), or one distance per fit row
if the fit table is larger. For a fixed column count, memory grows linearly
with the total number of rows.

Stack real then synthetic (positive) and stratify by origin in one seeded
50/50 split. Train a 240-tree random forest and histogram gradient boosting
on the training half only. JSON records `seed`, `n_fit`, `n` per origin,
`train_per_class`, `test_per_class`, `threshold` and `uncertainty`.
Under `detectors`, `random_forest` and `hist_gradient_boosting` report
held-out `auc`, `folded` and raw `ci95` using the independent audit's
2,000 bootstrap resamples conditional on training. Both folded AUCs must
be at most 0.55 for `screen`. For `equivalent`, both intervals must also
lie inside [0.45, 0.55].

`nearest_fit_ks` compares the full real and synthetic distance distributions
by two-sample KS statistic for `features` and `joint`. Neither votes.
As the report's `caveat` warns, passing cannot establish privacy or
indistinguishability.
