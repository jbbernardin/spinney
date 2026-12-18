# Independent synthetic fidelity audit

Use Python with NumPy, SciPy and scikit-learn. Run from the repository root.

```sh
python scripts/audit_synthetic.py --fit fit.csv --real holdout.csv --synthetic sample.csv --seed 17
```

Use an integer seed from 0 through 4294967295. Tiny samples can produce
constant predictions even on a shuffled control. Treat those runs as smoke
tests only.

Supply finite, headerless numeric CSVs with the same feature columns followed
by one target. Reserve the real holdout before fitting or tuning the generator.
Use equal even real and synthetic counts of at least 4, preferably multiples
of four for the real control (extra rows are left out of that control
only). Feature tuples must be unique within and across files.
Overlap checks cannot establish independence on their own.

The JSON report gives `seed`, `n` (real rows, which equals synthetic rows,
so each primary half holds n/2 rows per class), `threshold` (0.55),
`uncertainty`, `primary`, `real_vs_real`, `shuffled`, `shuffled_note`,
`diagnostics`, `screen`,
`equivalent` and `caveat`. Invalid input prints a message on stderr, no
report, and exits with status 2.
Each comparison gives `train_per_class`, `test_per_class` and results for
`features` and `joint` (includes target). Each view reports `logistic`,
`random_forest` and `hist_gradient_boosting`. Split each class randomly in
half before learning, including preprocessing. Only diagnostics use fit rows
after validation. Compare disjoint real groups for sanity. For the negative
control compare real rows with copies shuffled independently by column
within each half to destroy dependencies while preserving marginals.
Because both shuffled classes come from the same real rows, the independent
two-class bootstrap does not hold there, so shuffled intervals are descriptive
only and never feed the decisions.

Each detector reports held-out `auc`, `folded` (the larger of AUC and its
complement) and `ci95` (lower and upper raw AUC bounds conditional on
training, from a 2000-resample stratified bootstrap percentile interval
that resamples each class independently, computed in bounded batches).
All six primary folded estimates must be at most 0.55 to pass the screen.
Equivalence also requires every primary interval inside [0.45, 0.55].
Controls and diagnostics do not vote. Diagnostics include per-column
`ks` statistics, the largest absolute pairwise Pearson correlation change
(`max_correlation_difference`, over distinct column pairs only, skipping
constant columns, null if no pair remains) and median Euclidean feature distances to
the nearest fit row (`nearest_fit`, keyed by `real` and `synthetic`).
Distances depend on feature units. Passing cannot prove indistinguishability
or privacy.
