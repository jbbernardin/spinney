# Synthetic power plant benchmarks

`scripts/synthesize_benchmarks.py` is an opt-in generator that pairs a real
evaluation stream with a synthetic one of the same size, both scored by the
same model. It leaves the default grid and the
[real-data generator](real-benchmarks.md) unchanged and reuses the latter's
pinned archive, offline cache, SHA-256 checks, reader and trainer.

## Source and attribution

[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant),
Pınar Tüfekci and Heysem Kaya, UCI Machine Learning Repository, distributed
under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Only the first worksheet of `CCPP/Folds5x2_pp.xlsx` in
`combined+cycle+power+plant.zip` is read. AT, V, AP and RH predict PE.

## Recipe

1. Keep the first observed row for each distinct (AT, V, AP, RH) tuple.
2. Shuffle the tuples with the seed and assign about 40% to the real
   evaluation set (rounded to an even count for detector splits), 5% to calibration and the remaining 55% to fit.
3. Train one 100-tree, 31-leaf regression booster on fit only.
4. Synthesize exactly as many rows as the real evaluation set, from fit only.
   Standardize all five fit columns and find each row's 10 nearest other fit
   rows. For each candidate, draw a uniform anchor row and one of its
   neighbors as donor, then copy a random block of 2 to 3 columns from the
   donor and the rest from the anchor. PE always travels with one of the two
   blocks, so every row mixes exactly two real rows. Values are copied
   exactly, which keeps their recorded precision.
5. Reject any candidate whose features match a fit tuple or an earlier
   synthetic tuple. If 100 attempts per requested row do not produce enough
   new tuples, stop with an error rather than return fewer rows.

The holdout contributes only its row count. Calibration and evaluation rows
are never used to synthesize or train.

## Outputs

`OUT/fit.csv`, `OUT/real.csv` and `OUT/synthetic.csv` are headerless numeric
tables in AT, V, AP, RH, PE order. `OUT/cases/power_plant_real` and
`OUT/cases/power_plant_synthetic` are regular benchmark cases with the same
`model.txt` and `calibration.csv`, and feature-only `rows.csv` taken from the
real and synthetic tables. `OUT/manifest.json` records the seed, partition
sizes and source provenance.

## Limits

This is a detectable baseline. Comparing pairs of values against the fit
set can expose the donor blocks even when each row is new.

Mixing two nearby rows approximates local dependence. It can miss rare
combinations, smooth tails and create pairings that are physically
implausible. Anchors are uniform, so column marginals follow fit but are not
matched exactly. This is a benchmarking aid, not a privacy method: every
synthetic value and every two-column block is copied from a real
observation, so the output provides no privacy guarantee. Fidelity is not
checked here.

## Workflow

Set up the environment as in the [real-data workflow](real-benchmarks.md#native-benchmark-workflow),
then run the following from the repository root.

```sh
target/bench-venv/bin/python scripts/synthesize_benchmarks.py \
  --cache target/uci-cache --offline --out target/synthetic-benchmarks --seed 42

SPINNEY_BENCH_DIR=target/synthetic-benchmarks/cases \
SPINNEY_PYTHON=target/bench-venv/bin/python \
SPINNEY_RUN_ID=synthetic cargo bench --bench baselines
```

Omit `--offline` to fetch a missing archive. The output directory must be
empty or absent. Compare the two cases only within one run.
