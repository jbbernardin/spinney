# Baseline Benchmarks

See the [three-engine comparison](scorer-results.md) for measurements of
Naive, Flat and Scorer with every eligible baseline.
The current harness also measures Ranked. All four engines must match
LightGBM raw scores bit for bit before timing. Calibrated needs independent
calibration rows and is excluded from this fixed-engine comparison.
The [earlier Flat and Naive study](flat-results.md) predates Scorer.

Single-row inference latency study for `spinney` baselines (`lightgbm_c_api`,
`bosk`, `lleaves`, and `quickscorer_rs` where `leaves <= 128`).

## Dev-dependencies

The core crate (`[dependencies]`) has zero dependencies. The benchmark-only
`[dev-dependencies]` in `Cargo.toml` are:

- `spinney-bench-provenance` captures compiler flags and baseline versions
  for reports. Its build script runs only for dev targets.
- `serde` and `serde_json` decode case metadata and Criterion estimates.
- `criterion = { version = "0.5", default-features = false }`: Criterion harness
  required by `PLAN.md` section 5.
- `bosk = { version = "=0.1.0", default-features = false }`: pure-Rust LightGBM
  text-model baseline (`default-features = false` disables ONNX/CatBoost).
- `quickscorer = { git = "https://github.com/leomanne/quickscorer-rs", rev = "8314d03b5ef2d15385f8d0cd86d8f281d11b2d49" }`:
  QuickScorer bitvector baseline; not published on crates.io, so pinned to an
  exact git revision for reproducible measurements.

## Prerequisites and Platform Notes

- Rust toolchain >= 1.85 (edition 2024).
- A C compiler (`cc`, overridable via `CC`) for linking `lleaves` object files
  into shared libraries and running the mock Unix FFI test in the
  `benchmark_adapters` test target.
- Python 3.10+ with `lightgbm`, `numpy`, `scikit-learn`, `lleaves`, and
  `llvmlite<0.45` (`lleaves 1.3.0` uses `llvmlite.binding.PassManagerBuilder`,
  which was removed in `llvmlite 0.45`).
- Unix-only native adapters: dynamic loading (`dlopen`/`dlsym`) for
  `lightgbm_c_api` and `lleaves` is supported on Unix targets (macOS and Linux)
  only. Non-Unix targets return a clear prerequisite-unavailable error from
  those adapters.
- macOS `libomp` note: the `lightgbm` wheel links against `@rpath/libomp.dylib`.
  Either install `libomp` via Homebrew (`brew install libomp`) or set
  `DYLD_FALLBACK_LIBRARY_PATH` to a directory containing `libomp.dylib` (for
  example `scikit-learn`'s bundled `.dylibs` directory) plus `:/usr/lib`.

## Running Benchmarks

1. Create a local virtual environment under `target/` (excluded from git) and
   install Python dependencies:

```sh
uv venv --python 3.12 target/bench-venv
uv pip install --python target/bench-venv/bin/python \
  lightgbm numpy scikit-learn lleaves "llvmlite<0.45"
```

2. Generate the 18-case synthetic grid (`trees` in `{100, 500, 2000}`,
   `leaves` in `{31, 127, 255}`, `features` in `{30, 200}`) plus the public
   `breast_cancer_wisconsin` binary classification workload under
   `target/benchmarks` (not committed):

```sh
# On macOS without Homebrew libomp, prepend:
# DYLD_FALLBACK_LIBRARY_PATH="target/bench-venv/lib/python3.12/site-packages/sklearn/.dylibs:/usr/lib"
target/bench-venv/bin/python scripts/generate_benchmarks.py --output target/benchmarks
```

3. Run all eligible baselines across all generated cases in one run:

```sh
SPINNEY_RUN_ID=my-run \
SPINNEY_PYTHON=target/bench-venv/bin/python \
cargo bench --bench baselines
```

4. Locate outputs:

- Markdown summary report: `target/benchmarks/report-<run-id>.md`
- Raw Criterion estimates and sample data: `target/criterion/<case>/<baseline>/`

### Environment Variables

- `SPINNEY_BENCH_DIR`: directory containing generated cases (default
  `target/benchmarks`).
- `SPINNEY_PYTHON`: Python executable used to locate `lib_lightgbm` and compile
  `lleaves` models (default `python3`).
- `SPINNEY_LIGHTGBM_LIB`: explicit path to `lib_lightgbm.dylib` or
  `lib_lightgbm.so` (checked before Python auto-discovery and system paths).
- `SPINNEY_RUN_ID`: explicit run identifier included in the report header and
  filename (default `run-<unix-seconds>-<pid>`).
- `SPINNEY_MACHINE`: explicit neutral machine label recorded in the report
  (default: deterministic hash `host-<12-hex>` derived from the hostname).
- `SPINNEY_REPORT_SAMPLES`: number of individual single-row latency samples per
  baseline used for `Median (ns)`, `p99 (ns)`, and `ns / tree` (default `1000`).
- `SPINNEY_REQUIRE_NATIVE_TESTS`: set to `1` during `cargo test` to fail
  instead of skipping if `lib_lightgbm` or `lleaves` is not installed.

## Methodology

- **Output alignment**: All four baselines are configured to return raw scores
  (margins) on validated scalar numerical models (`num_class=1`,
  `num_tree_per_iteration=1`, no linear trees, no categorical splits,
  `regression` or `binary` objectives). `lightgbm_c_api` uses
  `C_API_PREDICT_RAW_SCORE` with `num_threads=1`; `lleaves` compiles with
  `raw_score=True, use_fp64=True`; `quickscorer_rs` natively returns raw scores;
  `bosk` 0.1.0 exposes only transformed outputs, so for binary models its
  in-memory header is normalized to `objective=regression` while leaving all
  trees, splits and leaves intact.
- **Pre-timing agreement verification**: Before timing any case, every baseline
  predicts all evaluation rows and is checked against `lightgbm_c_api` raw
  scores. `f64` baselines (`bosk`, `lleaves`) must agree within mixed tolerance
  `1e-11 * max(|ref|, 1.0)` on every row. `quickscorer_rs` operates on `f32`
  inputs, thresholds and leaf values; agreement requires median error
  `<= 1e-4 * max(median(|ref|), 1.0)` and at most `2` rows per case exceeding
  the per-row mixed tolerance `1e-3 * max(|ref|, 1.0)` (absolute `1e-3` for
  `|ref| <= 1.0`, relative `1e-3` for `|ref| > 1.0`).
- **Cache invalidation**: `lleaves` object and shared library artifacts are
  named using a 128-bit content fingerprint over `model.txt`, LLVM compile
  settings, `lleaves`/`llvmlite` versions, target triple, CPU name and features,
  and linker. The harness cleans stale cache files only inside each case's
  dedicated `.spinney-lleaves/` directory. The generator leaves caches alone.
- **Timing**: `Median (ns)`, `p99 (ns)`, and `ns / tree` are computed from the
  same distribution of individual overhead-subtracted `Instant` samples
  (`N=1000`, sequential row cycling after a full warmup pass) via
  `support::report()`. Before each Criterion `bench_function`, any existing
  `new/estimates.json` for that `(case, baseline)` is removed so
  `Criterion median (ns)` only reports adaptive-batching medians freshly written
  during this invocation (or `n/a` when skipped under `--test` or a filter).
  Host timer tick resolution and measured overhead are recorded in every report.

For fast predictors, use the Criterion median as the primary estimate of
steady-state time per call. The individual samples capture the distribution
of timed calls, including timer granularity and harness overhead. A measured
zero for back-to-back timer overhead can mean both reads fell in one tick.
For example, on the synthetic 100-tree, 31-leaf, 30-feature case below,
`lleaves` measured 708 ns per individually timed call versus 477.6 ns using
Criterion batching. The difference is about 48%. Do not apply a constant
correction or interpret the individual p99 as a pure model execution time.

## Measured Baseline Report (`baseline-2026-12-14-r3`)

This historical report predates the new cache layout and metadata checks.
Library paths were shortened for privacy and the per-case library names
were generalized. All numeric rows are unchanged from the saved run.

All 19 cases below were measured in one uninterrupted run on the same machine
(`cargo bench --bench baselines`, `SPINNEY_RUN_ID=baseline-2026-12-14-r3`).

- Run ID: `baseline-2026-12-14-r3`
- Machine: `host-956f24351596`
- CPU: `Apple M3`
- OS: `Darwin 25.6.0 arm64`
- Compiler: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- Flags: `profile=release, opt-level=3, debug=false, target=aarch64-apple-darwin, rustflags=(none)`
- Criterion: `0.5.1`
- Timer: resolution `41 ns`, median back-to-back overhead `0 ns`
- Output mode: raw score (margin) across all baselines; every baseline is verified against LightGBM C API raw scores on all evaluation rows before timing
- Sampling: single-row overhead-subtracted `Instant` samples (`N=1000`, sequential row cycling `0..row_count` after a full warmup pass) summarized by `support::report()` for `Median (ns)`, `p99 (ns)`, and `ns / tree`; fresh Criterion adaptive-batching medians (`estimates.json` cleared before each benchmark) shown in `Criterion median (ns)` as a cross-check

### Baselines

- `lightgbm_c_api`: version=`4.7.0`, library=`target/bench-venv/lib/python3.12/site-packages/lightgbm/lib/lib_lightgbm.dylib`, settings=`C_API_PREDICT_RAW_SCORE, C_API_DTYPE_FLOAT64, num_threads=1, SingleRowFast`
- `bosk`: version=`0.1.0`, settings=`default-features=false, raw_score via identity objective (binary header normalized to objective=regression because bosk 0.1.0 has no predict_raw API)`
- `lleaves`: version=`lleaves 1.3.0 (llvmlite 0.44.0)`, per-case fingerprinted shared libraries (`target/benchmarks/<case>/lleaves-<hash>.dylib`), settings=`raw_score=true, use_fp64=true, fblocksize=34, fcodemodel=large, finline=true, triple=arm64-apple-darwin25.6.0, cpu=apple-m1, linker=cc (-shared -lm)`
- `quickscorer_rs`: version=`0.1.0 (git rev 8314d03b5ef2d15385f8d0cd86d8f281d11b2d49)`, settings=`score_fast, raw_score, f32 inputs/thresholds/leaves, max_leaves=128`

### Results

| Dataset | Trees | Leaves (req/act) | Features | Baseline | Median (ns) | p99 (ns) | ns / tree | Criterion median (ns) | Max diff vs LightGBM |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lightgbm_c_api | 2916.0 | 4458.0 | 29.160 | 2851.9 | 0 (ref) |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | bosk | 1375.0 | 2750.0 | 13.750 | 1260.3 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lleaves | 250.0 | 375.0 | 2.500 | 245.8 | 4.44e-15 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | quickscorer_rs | 583.0 | 1167.0 | 5.830 | 658.5 | 2.82e-8 (0/114 >tol) |
| synthetic | 100 | 31/31 | 30 | lightgbm_c_api | 4083.0 | 5000.0 | 40.830 | 3441.1 | 0 (ref) |
| synthetic | 100 | 31/31 | 30 | bosk | 3458.0 | 4208.0 | 34.580 | 2991.9 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | lleaves | 708.0 | 1000.0 | 7.080 | 477.6 | 1.33e-15 |
| synthetic | 100 | 31/31 | 30 | quickscorer_rs | 875.0 | 1250.0 | 8.750 | 768.6 | 2.12e-8 (0/256 >tol) |
| synthetic | 100 | 31/31 | 200 | lightgbm_c_api | 4084.0 | 4959.0 | 40.840 | 3543.8 | 0 (ref) |
| synthetic | 100 | 31/31 | 200 | bosk | 3292.0 | 4000.0 | 32.920 | 2839.1 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | lleaves | 625.0 | 1042.0 | 6.250 | 434.0 | 7.77e-16 |
| synthetic | 100 | 31/31 | 200 | quickscorer_rs | 2792.0 | 3500.0 | 27.920 | 2520.0 | 1.34e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 30 | lightgbm_c_api | 7520.5 | 9125.0 | 75.205 | 7141.3 | 0 (ref) |
| synthetic | 100 | 127/127 | 30 | bosk | 6208.0 | 7000.0 | 62.080 | 5939.4 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | lleaves | 2083.0 | 2666.0 | 20.830 | 1779.1 | 2.66e-15 |
| synthetic | 100 | 127/127 | 30 | quickscorer_rs | 4292.0 | 5333.0 | 42.920 | 4305.6 | 2.20e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 200 | lightgbm_c_api | 7542.0 | 8875.0 | 75.420 | 6870.0 | 0 (ref) |
| synthetic | 100 | 127/127 | 200 | bosk | 6291.0 | 6958.0 | 62.910 | 5856.0 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | lleaves | 2250.0 | 2625.0 | 22.500 | 1934.1 | 1.11e-15 |
| synthetic | 100 | 127/127 | 200 | quickscorer_rs | 7625.0 | 8875.0 | 76.250 | 8197.2 | 1.63e-8 (0/256 >tol) |
| synthetic | 100 | 255/255 | 30 | lightgbm_c_api | 9541.0 | 10834.0 | 95.410 | 8787.1 | 0 (ref) |
| synthetic | 100 | 255/255 | 30 | bosk | 7875.0 | 8917.0 | 78.750 | 7698.9 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | lleaves | 2875.0 | 3458.0 | 28.750 | 2422.0 | 3.11e-15 |
| synthetic | 100 | 255/255 | 200 | lightgbm_c_api | 10500.0 | 11500.0 | 105.000 | 9134.5 | 0 (ref) |
| synthetic | 100 | 255/255 | 200 | bosk | 8792.0 | 10041.0 | 87.920 | 8329.7 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | lleaves | 2833.0 | 3333.0 | 28.330 | 2518.5 | 1.11e-15 |
| synthetic | 500 | 31/31 | 30 | lightgbm_c_api | 26084.0 | 28709.0 | 52.168 | 24989.0 | 0 (ref) |
| synthetic | 500 | 31/31 | 30 | bosk | 19708.0 | 21750.0 | 39.416 | 19405.6 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | lleaves | 6958.0 | 7583.0 | 13.916 | 6469.1 | 4.88e-15 |
| synthetic | 500 | 31/31 | 30 | quickscorer_rs | 3625.0 | 4459.0 | 7.250 | 3568.6 | 2.16e-8 (0/256 >tol) |
| synthetic | 500 | 31/31 | 200 | lightgbm_c_api | 26208.0 | 27958.0 | 52.416 | 25961.2 | 0 (ref) |
| synthetic | 500 | 31/31 | 200 | bosk | 23375.0 | 25583.0 | 46.750 | 22906.6 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | lleaves | 10292.0 | 11083.0 | 20.584 | 10094.4 | 3.11e-15 |
| synthetic | 500 | 31/31 | 200 | quickscorer_rs | 8375.0 | 9166.0 | 16.750 | 8122.1 | 1.44e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 30 | lightgbm_c_api | 50084.0 | 55542.0 | 100.168 | 48827.7 | 0 (ref) |
| synthetic | 500 | 127/127 | 30 | bosk | 34583.0 | 38334.0 | 69.166 | 34015.9 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | lleaves | 11667.0 | 12750.0 | 23.334 | 11352.5 | 3.55e-15 |
| synthetic | 500 | 127/127 | 30 | quickscorer_rs | 15916.0 | 18958.0 | 31.832 | 15857.6 | 2.25e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 200 | lightgbm_c_api | 54583.5 | 59042.0 | 109.167 | 53325.8 | 0 (ref) |
| synthetic | 500 | 127/127 | 200 | bosk | 43000.0 | 46125.0 | 86.000 | 42563.3 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | lleaves | 16167.0 | 18541.0 | 32.334 | 15760.2 | 3.11e-15 |
| synthetic | 500 | 127/127 | 200 | quickscorer_rs | 23709.0 | 25625.0 | 47.418 | 23591.6 | 1.57e-8 (0/256 >tol) |
| synthetic | 500 | 255/255 | 30 | lightgbm_c_api | 71292.0 | 80000.0 | 142.584 | 70391.6 | 0 (ref) |
| synthetic | 500 | 255/255 | 30 | bosk | 50458.5 | 57500.0 | 100.917 | 50445.2 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | lleaves | 16750.0 | 18291.0 | 33.500 | 16385.3 | 7.55e-15 |
| synthetic | 500 | 255/255 | 200 | lightgbm_c_api | 67125.0 | 73125.0 | 134.250 | 72903.8 | 0 (ref) |
| synthetic | 500 | 255/255 | 200 | bosk | 52958.0 | 58333.0 | 105.916 | 52967.6 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | lleaves | 19583.0 | 20791.0 | 39.166 | 19196.2 | 3.11e-15 |
| synthetic | 2000 | 31/31 | 30 | lightgbm_c_api | 69917.0 | 79583.0 | 34.959 | 69931.8 | 0 (ref) |
| synthetic | 2000 | 31/31 | 30 | bosk | 52229.0 | 60791.0 | 26.114 | 52354.0 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | lleaves | 16416.0 | 19625.0 | 8.208 | 17225.6 | 1.02e-14 |
| synthetic | 2000 | 31/31 | 30 | quickscorer_rs | 11458.0 | 13500.0 | 5.729 | 11406.4 | 2.16e-8 (0/256 >tol) |
| synthetic | 2000 | 31/31 | 200 | lightgbm_c_api | 81854.0 | 92292.0 | 40.927 | 82954.5 | 0 (ref) |
| synthetic | 2000 | 31/31 | 200 | bosk | 66792.0 | 73375.0 | 33.396 | 66762.4 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | lleaves | 24041.5 | 27334.0 | 12.021 | 23648.5 | 1.07e-14 |
| synthetic | 2000 | 31/31 | 200 | quickscorer_rs | 19041.0 | 19875.0 | 9.521 | 18547.7 | 1.47e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 30 | lightgbm_c_api | 183312.5 | 194916.0 | 91.656 | 168009.2 | 0 (ref) |
| synthetic | 2000 | 127/127 | 30 | bosk | 113292.0 | 122666.0 | 56.646 | 113374.7 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | lleaves | 37625.0 | 43917.0 | 18.812 | 40456.7 | 7.55e-15 |
| synthetic | 2000 | 127/127 | 30 | quickscorer_rs | 59125.0 | 72042.0 | 29.562 | 58841.6 | 2.25e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 200 | lightgbm_c_api | 219916.5 | 235709.0 | 109.958 | 219762.4 | 0 (ref) |
| synthetic | 2000 | 127/127 | 200 | bosk | 162562.5 | 171042.0 | 81.281 | 162319.4 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | lleaves | 62250.0 | 66500.0 | 31.125 | 61763.4 | 5.55e-15 |
| synthetic | 2000 | 127/127 | 200 | quickscorer_rs | 69166.0 | 75208.0 | 34.583 | 72480.2 | 1.57e-8 (0/256 >tol) |
| synthetic | 2000 | 255/255 | 30 | lightgbm_c_api | 273208.5 | 313167.0 | 136.604 | 296065.8 | 0 (ref) |
| synthetic | 2000 | 255/255 | 30 | bosk | 198563.0 | 212916.0 | 99.281 | 199230.4 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | lleaves | 98437.5 | 123250.0 | 49.219 | 117018.7 | 1.15e-14 |
| synthetic | 2000 | 255/255 | 200 | lightgbm_c_api | 324104.0 | 348333.0 | 162.052 | 321496.2 | 0 (ref) |
| synthetic | 2000 | 255/255 | 200 | bosk | 255500.0 | 276167.0 | 127.750 | 255658.1 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | lleaves | 165209.0 | 202000.0 | 82.605 | 193229.9 | 1.42e-14 |

### Notes

- `Median (ns)`, `p99 (ns)`, and `ns / tree` are computed from the same
  single-row overhead-subtracted `Instant` sample distribution via
  `support::report()` and are subject to the host timer tick quantization
  (`41 ns`). `Criterion median (ns)` is a fresh adaptive-batching cross-check
  written by Criterion during this invocation.
- `f64` baselines (`bosk`, `lleaves`) must match `lightgbm_c_api` raw scores
  within mixed tolerance `1e-11 * max(|ref|, 1.0)` on every evaluation row.
- `quickscorer_rs` uses `f32` inputs, thresholds and leaf values and supports at
  most `128` leaves per tree. Agreement against LightGBM `f64` raw scores uses a
  per-row mixed tolerance of `1e-3 * max(|ref|, 1.0)` (absolute `1e-3` for
  `|ref| <= 1.0`, relative `1e-3` for `|ref| > 1.0`), a median mixed tolerance
  of `1e-4 * max(median(|ref|), 1.0)`, and a hard cap of at most `2` divergent
  rows per case. Across all 13 eligible cases (3,186 total rows), 0 rows
  exceeded the per-row mixed tolerance.
- `bosk` 0.1.0 matched LightGBM C API raw scores bit-for-bit (`0.00e0` max diff)
  across all 19 cases; for the binary `breast_cancer_wisconsin` model its
  in-memory header was normalized to `objective=regression`.
- For `lleaves`, individually timed latency per tree on 255-leaf,
  200-feature models rose from `28.330 ns` (100
  trees) to `82.605 ns` (2000 trees). On 31-leaf ensembles with 500 or 2000
  trees, `quickscorer_rs` is faster than `lleaves` (`5.729 ns/tree` vs
  `8.208 ns/tree` at 2000 trees / 30 features).
