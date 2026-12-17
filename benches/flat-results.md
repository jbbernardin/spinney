# Flat and Naive on the same workloads

On this Apple M3, Flat had a lower single-row median than Naive and the
LightGBM C API on all 19 workloads. It beat bosk on 13 of 19 and
quickscorer-rs on 1 of 13 eligible workloads. lleaves was faster on all 19.
These comparisons use the Median (ns) column. The separately batched
Criterion medians change two counts to 14 of 19 against bosk and 3 of 13
against quickscorer-rs. Small differences near the timer resolution deserve
caution.

Both Spinney engines matched the raw LightGBM scores bit for bit on every
evaluation row. The table includes all eligible baselines in the same run.
The results describe warmed predictions on this machine and exclude model
loading and compilation. They do not establish why one engine is faster.

Follow the [setup instructions](README.md) and run the following command
with the benchmark environment active to repeat the sampling settings.

```sh
cargo bench --bench baselines -- --warm-up-time 0.2 --measurement-time 0.5 --sample-size 30
```

## Run details

The run used local revision `2b37357` before the branch was rebased.
Subsequent changes affected CI, cache publication, dependency pinning,
tests and documentation. The timed prediction code is unchanged.

- Run ID: `flat-2b37357-065144`
- Machine: `host-956f24351596`
- CPU: `Apple M3`
- OS: `Darwin 25.6.0 arm64`
- Compiler: `rustc 1.100.1 (20ddd0171 2026-11-25)`
- Flags: `profile=release, opt-level=3, debug=false, target=aarch64-apple-darwin, rustflags=(none)`
- Criterion: `0.5.1`
- Timer: resolution `41 ns`, median back-to-back overhead `0 ns`
- Output mode: raw score (margin) across all baselines; every baseline is verified against LightGBM C API raw scores on all evaluation rows before timing
- Sampling: single-row overhead-subtracted `Instant` samples (`N=5000`, sequential row cycling `0..row_count` after a full warmup pass) summarized by `support::report()` for `Median (ns)`, `p99 (ns)`, and `ns / tree`; fresh Criterion adaptive-batching medians (`estimates.json` cleared before each benchmark) shown in `Criterion median (ns)` as a cross-check

## Baselines

- `lightgbm_c_api`: version=`4.7.0`, library=`lib_lightgbm.dylib`, settings=`C_API_PREDICT_RAW_SCORE, C_API_DTYPE_FLOAT64, num_threads=1, SingleRowFast`
- `bosk`: version=`0.1.0`, settings=`default-features=false, raw_score via identity objective (binary header normalized to objective=regression because bosk 0.1.0 has no predict_raw API)`
- `lleaves`: version=`lleaves 1.3.0 (llvmlite 0.44.0)`, per-case fingerprinted shared libraries, settings=`raw_score=true, use_fp64=true, fblocksize=34, fcodemodel=large, finline=true, triple=arm64-apple-darwin25.6.0, cpu=apple-m1 features=, linker=cc (-shared -lm)`
- `quickscorer_rs`: version=`0.1.0 (git rev 8314d03b5ef2d15385f8d0cd86d8f281d11b2d49)`, settings=`score_fast, raw_score, f32 inputs/thresholds/leaves, max_leaves=128`
- `naive`: version=`0.1.0`, settings=`predict_raw, f64`
- `flat`: version=`0.1.0`, settings=`predict_raw, f64`

## Results

| Dataset | Trees | Leaves (req/act) | Features | Baseline | Median (ns) | p99 (ns) | ns / tree | Criterion median (ns) | Max diff vs LightGBM |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lightgbm_c_api | 2667.0 | 3958.0 | 26.670 | 2827.2 | 0 (ref) |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | bosk | 1167.0 | 1583.0 | 11.670 | 1203.6 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lleaves | 250.0 | 292.0 | 2.500 | 236.6 | 4.44e-15 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | quickscorer_rs | 542.0 | 1125.0 | 5.420 | 622.6 | 2.82e-8 (0/114 >tol) |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | naive | 3708.5 | 5667.0 | 37.085 | 3662.7 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | flat | 709.0 | 1042.0 | 7.090 | 755.9 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | lightgbm_c_api | 6958.0 | 7875.0 | 69.580 | 6961.5 | 0 (ref) |
| synthetic | 100 | 127/127 | 200 | bosk | 6125.0 | 7083.0 | 61.250 | 5912.0 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | lleaves | 2083.0 | 2417.0 | 20.830 | 2118.6 | 1.11e-15 |
| synthetic | 100 | 127/127 | 200 | quickscorer_rs | 7708.0 | 8625.0 | 77.080 | 7746.6 | 1.63e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 200 | naive | 7292.0 | 8250.0 | 72.920 | 7247.1 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | flat | 4875.0 | 5667.0 | 48.750 | 4647.7 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | lightgbm_c_api | 7250.0 | 8291.0 | 72.500 | 7199.2 | 0 (ref) |
| synthetic | 100 | 127/127 | 30 | bosk | 6333.0 | 7125.0 | 63.330 | 6053.9 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | lleaves | 1917.0 | 2292.0 | 19.170 | 1963.8 | 2.66e-15 |
| synthetic | 100 | 127/127 | 30 | quickscorer_rs | 4625.0 | 5833.0 | 46.250 | 4839.5 | 2.20e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 30 | naive | 7917.0 | 9167.0 | 79.170 | 7900.2 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | flat | 5083.0 | 5959.0 | 50.830 | 4747.4 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | lightgbm_c_api | 9416.0 | 10417.0 | 94.160 | 9319.2 | 0 (ref) |
| synthetic | 100 | 255/255 | 200 | bosk | 7833.0 | 8667.0 | 78.330 | 7576.1 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | lleaves | 2417.0 | 2833.0 | 24.170 | 2480.0 | 1.11e-15 |
| synthetic | 100 | 255/255 | 200 | naive | 9292.0 | 10334.0 | 92.920 | 9223.6 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | flat | 6458.0 | 7500.0 | 64.580 | 6212.2 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | lightgbm_c_api | 9666.0 | 11042.0 | 96.660 | 9932.6 | 0 (ref) |
| synthetic | 100 | 255/255 | 30 | bosk | 7917.0 | 9041.0 | 79.170 | 7696.0 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | lleaves | 2500.0 | 3000.0 | 25.000 | 2538.1 | 3.11e-15 |
| synthetic | 100 | 255/255 | 30 | naive | 9750.0 | 11458.0 | 97.500 | 9729.4 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | flat | 6542.0 | 7792.0 | 65.420 | 6300.1 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | lightgbm_c_api | 3666.0 | 4125.0 | 36.660 | 3452.5 | 0 (ref) |
| synthetic | 100 | 31/31 | 200 | bosk | 3125.0 | 3750.0 | 31.250 | 3098.5 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | lleaves | 459.0 | 667.0 | 4.590 | 530.0 | 7.77e-16 |
| synthetic | 100 | 31/31 | 200 | quickscorer_rs | 2375.0 | 2917.0 | 23.750 | 2708.5 | 1.34e-8 (0/256 >tol) |
| synthetic | 100 | 31/31 | 200 | naive | 3750.0 | 4292.0 | 37.500 | 3687.3 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | flat | 2584.0 | 3083.0 | 25.840 | 2566.2 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | lightgbm_c_api | 3458.0 | 4084.0 | 34.580 | 3441.5 | 0 (ref) |
| synthetic | 100 | 31/31 | 30 | bosk | 3292.0 | 3875.0 | 32.920 | 2976.5 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | lleaves | 458.0 | 625.0 | 4.580 | 499.2 | 1.33e-15 |
| synthetic | 100 | 31/31 | 30 | quickscorer_rs | 750.0 | 917.0 | 7.500 | 740.9 | 2.12e-8 (0/256 >tol) |
| synthetic | 100 | 31/31 | 30 | naive | 4250.0 | 4958.0 | 42.500 | 4218.9 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | flat | 2709.0 | 3208.0 | 27.090 | 2523.2 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | lightgbm_c_api | 228750.0 | 240208.0 | 114.375 | 229230.7 | 0 (ref) |
| synthetic | 2000 | 127/127 | 200 | bosk | 153834.0 | 168125.0 | 76.917 | 154880.8 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | lleaves | 56833.0 | 64250.0 | 28.416 | 56846.6 | 5.55e-15 |
| synthetic | 2000 | 127/127 | 200 | quickscorer_rs | 69458.0 | 77833.0 | 34.729 | 69394.9 | 1.57e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 200 | naive | 254500.0 | 343334.0 | 127.250 | 234310.0 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | flat | 164708.5 | 173792.0 | 82.354 | 164682.2 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | lightgbm_c_api | 170917.0 | 180916.0 | 85.459 | 170764.3 | 0 (ref) |
| synthetic | 2000 | 127/127 | 30 | bosk | 107916.0 | 120625.0 | 53.958 | 107781.6 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | lleaves | 37125.0 | 42500.0 | 18.562 | 37117.0 | 7.55e-15 |
| synthetic | 2000 | 127/127 | 30 | quickscorer_rs | 57708.0 | 70416.0 | 28.854 | 57312.9 | 2.25e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 30 | naive | 180959.0 | 196834.0 | 90.480 | 168341.0 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | flat | 114750.0 | 124541.0 | 57.375 | 114923.1 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | lightgbm_c_api | 368167.0 | 395333.0 | 184.083 | 372072.9 | 0 (ref) |
| synthetic | 2000 | 255/255 | 200 | bosk | 228500.0 | 253875.0 | 114.250 | 226591.4 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | lleaves | 163459.0 | 201916.0 | 81.730 | 182446.4 | 1.42e-14 |
| synthetic | 2000 | 255/255 | 200 | naive | 519291.5 | 584167.0 | 259.646 | 521819.9 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | flat | 250667.0 | 286875.0 | 125.334 | 247323.2 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | lightgbm_c_api | 319000.0 | 492834.0 | 159.500 | 336127.0 | 0 (ref) |
| synthetic | 2000 | 255/255 | 30 | bosk | 180375.0 | 192709.0 | 90.188 | 178696.6 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | lleaves | 91562.5 | 162375.0 | 45.781 | 115515.5 | 1.15e-14 |
| synthetic | 2000 | 255/255 | 30 | naive | 339750.0 | 378167.0 | 169.875 | 352736.7 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | flat | 199458.0 | 319083.0 | 99.729 | 190663.8 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | lightgbm_c_api | 85917.0 | 92584.0 | 42.959 | 86326.6 | 0 (ref) |
| synthetic | 2000 | 31/31 | 200 | bosk | 66958.0 | 74417.0 | 33.479 | 67061.0 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | lleaves | 23792.0 | 26459.0 | 11.896 | 23807.1 | 1.07e-14 |
| synthetic | 2000 | 31/31 | 200 | quickscorer_rs | 19750.0 | 20750.0 | 9.875 | 18405.9 | 1.47e-8 (0/256 >tol) |
| synthetic | 2000 | 31/31 | 200 | naive | 85125.0 | 92708.0 | 42.562 | 85277.2 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | flat | 55875.0 | 61834.0 | 27.938 | 56080.5 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | lightgbm_c_api | 69729.5 | 78792.0 | 34.865 | 69570.7 | 0 (ref) |
| synthetic | 2000 | 31/31 | 30 | bosk | 52145.5 | 62875.0 | 26.073 | 51057.5 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | lleaves | 17459.0 | 20542.0 | 8.729 | 15937.7 | 1.02e-14 |
| synthetic | 2000 | 31/31 | 30 | quickscorer_rs | 11459.0 | 13458.0 | 5.729 | 11455.4 | 2.16e-8 (0/256 >tol) |
| synthetic | 2000 | 31/31 | 30 | naive | 69166.0 | 78083.0 | 34.583 | 70052.3 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | flat | 43875.0 | 55750.0 | 21.938 | 43603.9 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | lightgbm_c_api | 55041.0 | 59375.0 | 110.082 | 55365.4 | 0 (ref) |
| synthetic | 500 | 127/127 | 200 | bosk | 40542.0 | 44209.0 | 81.084 | 40406.5 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | lleaves | 15833.0 | 16625.0 | 31.666 | 15921.1 | 3.11e-15 |
| synthetic | 500 | 127/127 | 200 | quickscorer_rs | 24917.0 | 27042.0 | 49.834 | 24860.2 | 1.57e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 200 | naive | 62083.0 | 67375.0 | 124.166 | 62098.7 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | flat | 40583.0 | 43458.0 | 81.166 | 40347.6 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | lightgbm_c_api | 50437.5 | 55875.0 | 100.875 | 50308.9 | 0 (ref) |
| synthetic | 500 | 127/127 | 30 | bosk | 34500.0 | 38375.0 | 69.000 | 33277.0 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | lleaves | 12333.0 | 13667.0 | 24.666 | 12125.3 | 3.55e-15 |
| synthetic | 500 | 127/127 | 30 | quickscorer_rs | 15958.0 | 19084.0 | 31.916 | 15918.3 | 2.25e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 30 | naive | 57791.0 | 64916.0 | 115.582 | 57767.4 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | flat | 32500.0 | 38833.0 | 65.000 | 32939.5 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | lightgbm_c_api | 67458.0 | 73875.0 | 134.916 | 67281.9 | 0 (ref) |
| synthetic | 500 | 255/255 | 200 | bosk | 50958.0 | 57084.0 | 101.916 | 50972.7 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | lleaves | 19167.0 | 21500.0 | 38.334 | 19234.5 | 3.11e-15 |
| synthetic | 500 | 255/255 | 200 | naive | 65917.0 | 72792.0 | 131.834 | 65993.3 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | flat | 49084.0 | 53333.0 | 98.168 | 48741.3 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | lightgbm_c_api | 71750.0 | 80334.0 | 143.500 | 71910.1 | 0 (ref) |
| synthetic | 500 | 255/255 | 30 | bosk | 48667.0 | 55750.0 | 97.334 | 48208.5 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | lleaves | 16292.0 | 17709.0 | 32.584 | 16294.1 | 7.55e-15 |
| synthetic | 500 | 255/255 | 30 | naive | 72395.5 | 82083.0 | 144.791 | 72198.4 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | flat | 49417.0 | 54875.0 | 98.834 | 49222.3 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | lightgbm_c_api | 26416.0 | 28125.0 | 52.832 | 25578.8 | 0 (ref) |
| synthetic | 500 | 31/31 | 200 | bosk | 21750.0 | 24291.0 | 43.500 | 22989.9 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | lleaves | 9208.0 | 9625.0 | 18.416 | 9256.8 | 3.11e-15 |
| synthetic | 500 | 31/31 | 200 | quickscorer_rs | 7583.0 | 8208.0 | 15.166 | 7296.6 | 1.44e-8 (0/256 >tol) |
| synthetic | 500 | 31/31 | 200 | naive | 26875.0 | 28625.0 | 53.750 | 26908.5 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | flat | 18583.0 | 19917.0 | 37.166 | 18301.5 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | lightgbm_c_api | 26042.0 | 28250.0 | 52.084 | 26165.8 | 0 (ref) |
| synthetic | 500 | 31/31 | 30 | bosk | 19375.0 | 21459.0 | 38.750 | 19233.2 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | lleaves | 7458.0 | 7958.0 | 14.916 | 7328.7 | 4.88e-15 |
| synthetic | 500 | 31/31 | 30 | quickscorer_rs | 3541.0 | 4125.0 | 7.082 | 3529.2 | 2.16e-8 (0/256 >tol) |
| synthetic | 500 | 31/31 | 30 | naive | 29500.0 | 32541.0 | 59.000 | 29547.5 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | flat | 15792.0 | 18458.0 | 31.584 | 15727.5 | 0.00e0 |

## Notes

- `Median (ns)`, `p99 (ns)`, and `ns / tree` are computed from the same single-row overhead-subtracted `Instant` sample distribution via `support::report()` and are subject to the host timer tick quantization (`41 ns`). `Criterion median (ns)` is a fresh adaptive-batching cross-check written by Criterion during this invocation.
- `f64` baselines (`bosk`, `lleaves`) must match `lightgbm_c_api` raw scores within mixed tolerance `1e-11 * max(|ref|, 1.0)` on every evaluation row.
- `quickscorer_rs` uses `f32` inputs, thresholds and leaf values and supports at most `128` leaves per tree. Agreement against LightGBM `f64` raw scores uses a per-row mixed tolerance of `1e-3 * max(|ref|, 1.0)` (absolute `1e-3` for `|ref| <= 1.0`, relative `1e-3` for `|ref| > 1.0`), a median mixed tolerance of `1e-4 * max(median(|ref|), 1.0)`, and a hard cap of at most `2` divergent rows per case. Across 13 eligible cases (3186 total rows), 0 rows exceeded the per-row mixed tolerance.
- `bosk` 0.1.0 has no raw-score API; for binary models its in-memory header is normalized to `objective=regression` so all engines execute raw-score traversal.
