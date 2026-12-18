# Choosing a compiled scorer for one model

The opt-in selector has the following contract. Run from the checkout with
the Cargo dependencies cached locally.

```sh
python3 scripts/select_fixed.py --case caseDir --out newDir --rounds 7
```

Supply the three [profiling inputs](profile-static.md) in `caseDir`.
Use finite numeric rows of model width. Calibration and evaluation must
be disjoint by numeric value. Supply at least two calibration rows and
a positive odd number of rounds (default 7). Use a new output directory.

The first half of calibration (rounded down) trains optional PGO. The
remaining rows select the scorer, even when PGO is disabled. Keep training
and selector vectors disjoint. Only supply `--llvm-profdata PATH` for a
trusted matching tool outside the case directory.

| Decision name | Generator |
| --- | --- |
| plain | static_trees |
| pool | static_trees --pool all |
| mask | mask_trees, skipped with a diagnostic for leaf or table limits |
| pgo | pooled static_trees with [profile_static](profile-static.md) when requested |

All builds use the same private model snapshot. The selector checks raw
score bits against plain on every selector row. Each library runs the same
warmed Rust driver in a separate executable. Each round measures repeated
single-row raw predictions with inputs and outputs passed through
`black_box`. A warm-up of about 50 ms fixes the number of passes over the
selector rows, so every round makes the same calls. The lowest median wins,
with ties resolved by ascending name.

Only after fixing the winner does the tool compare its raw bits with plain
on every held-out row. A mismatch aborts publication. On success keep
`libspinney_fixed.rlib` and `decision.json` together. The decision records
`model_sha256` over the original bytes, `timings_ns` by name and round,
`selected`, `rustc` version and `flags` for library compilation.
Use a separate prospective benchmark for published performance comparisons.
