# Hardware benchmarks

The `Hardware benchmarks` workflow (`.github/workflows/hardware.yml`) runs the
existing `cargo bench --bench baselines` harness on identical inputs across
`ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15` and `macos-15-intel`. It runs on
pull requests to `dev` that touch the workflow, its scripts or its tests, and on manual
dispatch. It has read-only permissions and never merges anything.

1. One Ubuntu job with Python 3.12 runs the offline unit tests, generates the
   inputs once and uploads them with a `SHA256SUMS` manifest. A separate
   `hardware-generator` artifact records its `pip freeze`, Python version,
   `uname -a` and the manifest.
2. Each runner downloads the inputs and checks them against the manifest. Any
   missing, changed or extra input file, symlink or malformed manifest fails the job
   before Cargo starts.
3. Each runner makes two independent short harness runs, each with its own
   run ID. Runner jobs are independent (`fail-fast: false`).
   The workflow passes `--generated`, so both runs also time the generated
   Rust scorer described below.

## Local reproduction

Pinned dependencies: `lightgbm==4.7.0` and `numpy==2.5.5` everywhere,
`scikit-learn==1.10.0` for generation and the macOS OpenMP runtime, and `lleaves==1.3.0` with
`llvmlite==0.44.0` for benchmarking. On macOS, install `libomp`
(`brew install libomp`) or use the runtime bundled in the pinned scikit-learn
wheel as the workflow does. Run every command from the repository root.

```sh
python3 -m venv target/hardware-venv
target/hardware-venv/bin/python -m pip install lightgbm==4.7.0 numpy==2.5.5 \
  scikit-learn==1.10.0 lleaves==1.3.0 llvmlite==0.44.0
export OMP_NUM_THREADS=1 SPINNEY_PYTHON=target/hardware-venv/bin/python
$SPINNEY_PYTHON -B -m scripts.hardware generate target/hardware-inputs
$SPINNEY_PYTHON -B -m scripts.hardware verify target/hardware-inputs
$SPINNEY_PYTHON -B -m scripts.hardware benchmark target/hardware-inputs --machine my-host --generated
```

To reuse the CI inputs, download the `hardware-inputs` artifact into an empty
directory and run `verify` and `benchmark` on it instead of `generate`.

The four bounded cases use the LLVM small code model for `lleaves` on all
hosts. The large code model produces absolute relocations on Linux Arm64
that fail when linking the benchmark shared library. The driver sets
`SPINNEY_LLEAVES_SMALL_MODEL` at Cargo build time. The chosen value is part
of the native cache key and the report. Leave this variable unset for the
full grid, where very large models can exceed small code model limits.

`benchmark` verifies the inputs, then runs this twice with a fresh
`SPINNEY_RUN_ID` each time, `SPINNEY_REPORT_SAMPLES=1000` and
`OMP_NUM_THREADS=1`:

```sh
cargo bench --bench baselines -- --warm-up-time 0.03 --measurement-time 0.08 --sample-size 15
```

The harness checks every engine and native competitor against LightGBM raw
scores before timing. `benchmark` refuses to start if any case already has a
`.spinney-lleaves/` directory, because the harness loads an existing compiled
library without rebuilding it. The first run then compiles `lleaves` into each
case's `.spinney-lleaves/` directory and the second run reuses it. Delete those
directories before benchmarking the same inputs again. The caches and the
`report-*.md` files are the only extra files `verify` accepts. The unit tests
run without network or benchmarking:

```sh
python3 -B -m unittest discover -s tests -p 'test_hardware*.py'
```

## Generated scorer

`benchmark --generated` adds the `generated` engine from
[static scorer comparisons](bench-static.md) to both short runs. Without the
flag the command behaves as before and ignores any
`SPINNEY_BENCH_STATIC_REGISTRY` in the environment.

With the flag, after the inputs pass `verify` and the cache check, the driver
builds the `static_trees` example once and writes one temporary registry
outside the input directory, using the `scripts/bench_static.py` helpers. Each
model is copied to that private directory and its SHA-256 is checked against
the digest from the first `verify` before generation, so a model changed while
Cargo builds stops the command before any benchmark runs. The registry holds
only generator output and the exact verified model bytes. Both runs
share this registry and its private `lleaves` caches, so no
`.spinney-lleaves/` directory is created in the inputs. The registry and
caches are deleted when the command ends. A report missing a `generated` row
for any case fails the command before anything is published, and the inputs
are verified again after the second run.

These are short hosted trials. The `generated` ratio, like every other ratio,
compares engines on the same host, case, inputs and run against `lleaves`.
It makes no claim about performance elsewhere.

## Inputs

| Case | Source | Task | Trees | Leaves | Features | Rows |
|---|---|---|---:|---:|---:|---:|
| `breast_cancer_wisconsin` | existing generator, [load_breast_cancer](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) | binary | 100 | 31 | 30 | 114 |
| `synthetic_t100_l31_f200` | existing generator | regression | 100 | 31 | 200 | 256 |
| `diabetes` | [load_diabetes](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) | regression | 64 | 15 | 10 | 88 |
| `digits` | [load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) | binary, odd vs even digit | 64 | 15 | 64 | 256 |

The first two cases reuse `scripts/generate_benchmarks.py` unchanged. For the
two small cases, `split_indices` shuffles row indices with seed 42 and holds
out a fifth of the rows, at most 256, which are never used for training. All
three real datasets ship with scikit-learn, so generation needs no download.
Original sources:

- Breast Cancer Wisconsin (Diagnostic): W. N. Street, W. H. Wolberg and
  O. L. Mangasarian, UCI Machine Learning Repository,
  <https://doi.org/10.24432/C5DW2B>.
- Diabetes: B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least Angle
  Regression", Annals of Statistics 32(2), 2004,
  <https://doi.org/10.1214/009053604000000067>.
- Digits: the test set of E. Alpaydin and C. Kaynak, Optical Recognition of
  Handwritten Digits, UCI Machine Learning Repository,
  <https://doi.org/10.24432/C50P49>.

## Reports

Each runner must upload both raw Markdown reports. The artifact
`hardware-report-<runner>` includes `provenance.txt` (runner, commit,
`uname -a`, `rustc -vV`, Cargo
and Python versions, `pip freeze`, `RUSTFLAGS` and the input manifest). Each
report also records CPU, OS and architecture, compiler, build flags, target
and every competitor version.

The job summary has one table per run: each engine's Criterion median divided
by the `lleaves` Criterion median for the same host, case and run. Lower is
faster. A missing, duplicate or non-positive measurement fails the job. Only
compare ratios within one table. GitHub runners differ in CPU and load, so
comparing values across hosts or runs is not meaningful.
