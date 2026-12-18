# Profile-guided scorers on hardware runners

The `Profile hardware` workflow (`.github/workflows/profile-hardware.yml`)
times `--pool all` PGO scorers from [`profile_static.py`](profile-static.md)
against `lleaves` and the other native baselines in the real
`cargo bench --bench baselines` harness. It runs on the four
[hardware](hardware.md) runners, on manual dispatch and on pull requests to
`dev` that touch the workflow, `scripts/profile_hardware.py` or its tests. It
has read-only permissions.

## Inputs

One Ubuntu job runs `python -B -m scripts.profile_hardware generate INPUTS
--cache CACHE` and uploads six cases sealed by `SHA256SUMS`. Each case holds
exactly `case.json`, `model.txt`, `rows.csv` and `calibration.csv`.

- The four [hardware cases](hardware.md#inputs) come from
  `scripts.hardware.generate`. Their training splits are regenerated with the
  same seeds, and the matching held-out split must equal `rows.csv`.
  `calibration.csv` holds the first 1024 training rows whose feature vector
  does not appear in `rows.csv`.
- `power_plant_real` comes from `scripts/synthesize_benchmarks.py` (UCI
  Combined Cycle Power Plant, downloaded into `CACHE` and checked against its
  pinned digest). `power_plant_centered` comes from
  `smooth_power.smooth(..., centered=True)` and `smooth_power.write_case`. Both
  share the real model and calibration split. The donor-based synthetic case
  and sidecar files are not kept.

`verify` requires the exact inventory: no extra files or directories, no
symlinks, no `.spinney-lleaves/` caches or reports, and every file matching
`SHA256SUMS`. Every evaluation and calibration split must be finite, have the
model width and share no feature vector. The two POWER cases must have
identical `model.txt` and `calibration.csv`. No file from the inputs is ever
executed or compiled as code.

## Benchmark

`benchmark INPUTS --machine HOST --out OUT` verifies the inputs, then:

1. Groups cases by model digest and copies each group's model, calibration
   and all of its `rows.csv` files into a private snapshot, checking every
   byte against the verified digest.
2. Runs `profile_static.build(..., pool="all")` once per distinct model, with
   `-Cmetadata=<digest prefix>` on all three compiles so several
   `spinney_fixed` crates can link into one binary. Each build checks the
   profiled scorer bit for bit against the plain build on every evaluation row
   bound to that model. The two POWER cases share one crate.
3. Writes a private `GeneratedCase` registry whose `raw` functions call those
   crates, and adds `--extern=spinney_fixed_<prefix>=.../libspinney_fixed-<prefix>.rlib`
   and `-Ldependency=...` to `CARGO_ENCODED_RUSTFLAGS`. `lleaves` caches live
   in the same temporary directory.
4. Runs the hardware harness twice with the same Criterion arguments,
   `OMP_NUM_THREADS=1` and `SPINNEY_LLEAVES_SMALL_MODEL=1`. Each report moves
   to `OUT` and must have the expected machine and run ID and a positive
   median for every engine, including `generated`, on all six cases.
5. Verifies the inputs again and only then writes `OUT/ratios.json`: each
   Criterion median divided by the `lleaves` median from the same run and
   case, keyed by run ID, dataset and engine.

The artifact `profile-hardware-report-<runner>` holds `provenance.txt` and
`runs/` with both raw reports and `ratios.json`. Ratios compare engines on one
host and run only. Do not compare them across hosts.

## Local reproduction

Install the [hardware](hardware.md#local-reproduction) dependencies plus
`scipy` and `openpyxl` for generation, and
`rustup component add llvm-tools-preview`. From the repository root:

```sh
$SPINNEY_PYTHON -B -m scripts.profile_hardware generate target/profile-inputs --cache target/uci-cache
cargo fetch
$SPINNEY_PYTHON -B -m scripts.profile_hardware benchmark target/profile-inputs \
    --machine my-host --out target/profile-report
```

The offline tests need only Python and `rustc`:

```sh
python3 -B -m unittest discover -s tests -p test_profile_hardware.py
```
