# Single-row latency with Scorer, Flat and Naive

On the Apple M3, Scorer recorded a lower median latency than Flat on
14 of 19 workloads and a lower median than the LightGBM C API on 18 of 19.
It beat bosk on 15 and lleaves on three. The f32 quickscorer-rs implementation
had lower medians on 12 of 13 eligible workloads. Both scored 2,750 ns on
the synthetic case with 100 trees, 31 leaves and 200 features.

These counts use the individually timed median. The batched Criterion
median yields 14 wins against Flat, 17 against LightGBM, 15 against bosk,
four against lleaves and one against quickscorer-rs. The results describe one warmed run. The library choice
for a specific workload also depends on precision, model size and load time.

## Reproduction

Use the [benchmark setup](README.md#running-benchmarks) with the engine
and harness code at `4192de3`. Run all cases together with the benchmark
environment active. Generated models and compiled lleaves libraries were
prepared before timing.

```sh
SPINNEY_REPORT_SAMPLES=5000 cargo bench --bench baselines -- \
  --warm-up-time 0.2 --measurement-time 0.5 --sample-size 30
```

The LightGBM library path was supplied explicitly. Its file matched the
installed LightGBM 4.7.0 Python package's library (SHA-256
`bc392db609d97730a9ed2acec7a56529b356c03dfad39bebf689523fed7dff18`).
The generated report labels the version unknown for an explicit path.
All three Spinney engines matched the raw reference scores bit for bit
on every evaluation row before timing.

## Run details

- Run ID: `scorer-20261217-125137`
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

- `lightgbm_c_api`: version=`unknown (SPINNEY_LIGHTGBM_LIB)`, library=`lib_lightgbm.dylib`, settings=`C_API_PREDICT_RAW_SCORE, C_API_DTYPE_FLOAT64, num_threads=1, SingleRowFast`
- `bosk`: version=`0.1.0`, settings=`default-features=false, raw_score via identity objective (binary header normalized to objective=regression because bosk 0.1.0 has no predict_raw API)`
- `lleaves`: version=`lleaves 1.3.0 (llvmlite 0.44.0)`, per-case fingerprinted shared libraries, settings=`raw_score=true, use_fp64=true, fblocksize=34, fcodemodel=large, finline=true, triple=arm64-apple-darwin25.6.0, cpu=apple-m1 features=, linker=cc (-shared -lm)`
- `quickscorer_rs`: version=`0.1.0 (git rev 8314d03b5ef2d15385f8d0cd86d8f281d11b2d49)`, settings=`score_fast, raw_score, f32 inputs/thresholds/leaves, max_leaves=128`
- `naive`: version=`0.1.0`, settings=`predict_raw, f64`
- `flat`: version=`0.1.0`, settings=`predict_raw, f64`
- `scorer`: version=`0.1.0`, settings=`predict_raw, f64`

## Results

| Dataset | Trees | Leaves (req/act) | Features | Baseline | Median (ns) | p99 (ns) | ns / tree | Criterion median (ns) | Max diff vs LightGBM |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lightgbm_c_api | 3250.0 | 5875.0 | 32.500 | 3314.1 | 0 (ref) |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | bosk | 1500.0 | 6833.0 | 15.000 | 1335.2 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | lleaves | 291.0 | 375.0 | 2.910 | 274.7 | 4.44e-15 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | quickscorer_rs | 625.0 | 1250.0 | 6.250 | 691.0 | 2.82e-8 (0/114 >tol) |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | naive | 5166.0 | 18500.0 | 51.660 | 5001.0 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | flat | 833.0 | 1625.0 | 8.330 | 804.3 | 0.00e0 |
| breast_cancer_wisconsin | 100 | 31/31 | 30 | scorer | 1166.0 | 2958.0 | 11.660 | 1271.3 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | lightgbm_c_api | 8375.0 | 11083.0 | 83.750 | 8710.0 | 0 (ref) |
| synthetic | 100 | 127/127 | 200 | bosk | 6958.0 | 18750.0 | 69.580 | 6644.8 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | lleaves | 2500.0 | 3417.0 | 25.000 | 2258.4 | 1.11e-15 |
| synthetic | 100 | 127/127 | 200 | quickscorer_rs | 8084.0 | 9916.0 | 80.840 | 8175.0 | 1.63e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 200 | naive | 8375.0 | 10750.0 | 83.750 | 8322.8 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | flat | 6209.0 | 12458.0 | 62.090 | 5513.3 | 0.00e0 |
| synthetic | 100 | 127/127 | 200 | scorer | 8292.0 | 10584.0 | 82.920 | 8547.7 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | lightgbm_c_api | 9417.0 | 86916.0 | 94.170 | 8629.9 | 0 (ref) |
| synthetic | 100 | 127/127 | 30 | bosk | 8417.0 | 141584.0 | 84.170 | 42368.8 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | lleaves | 2291.0 | 4833.0 | 22.910 | 2823.3 | 2.66e-15 |
| synthetic | 100 | 127/127 | 30 | quickscorer_rs | 5042.0 | 24042.0 | 50.420 | 6046.4 | 2.20e-8 (0/256 >tol) |
| synthetic | 100 | 127/127 | 30 | naive | 9667.0 | 87041.0 | 96.670 | 9494.2 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | flat | 7250.0 | 69167.0 | 72.500 | 27615.0 | 0.00e0 |
| synthetic | 100 | 127/127 | 30 | scorer | 5542.0 | 63583.0 | 55.420 | 5625.8 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | lightgbm_c_api | 12250.0 | 35125.0 | 122.500 | 13927.7 | 0 (ref) |
| synthetic | 100 | 255/255 | 200 | bosk | 10333.0 | 41333.0 | 103.330 | 12064.7 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | lleaves | 3208.0 | 4167.0 | 32.080 | 4001.8 | 1.11e-15 |
| synthetic | 100 | 255/255 | 200 | naive | 11125.0 | 38459.0 | 111.250 | 11733.6 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | flat | 8667.0 | 27792.0 | 86.670 | 8612.5 | 0.00e0 |
| synthetic | 100 | 255/255 | 200 | scorer | 14125.0 | 18500.0 | 141.250 | 14871.2 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | lightgbm_c_api | 11000.0 | 28000.0 | 110.000 | 12355.5 | 0 (ref) |
| synthetic | 100 | 255/255 | 30 | bosk | 9209.0 | 22792.0 | 92.090 | 9524.9 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | lleaves | 3167.0 | 13708.0 | 31.670 | 5911.1 | 3.11e-15 |
| synthetic | 100 | 255/255 | 30 | naive | 12166.5 | 76000.0 | 121.665 | 12736.7 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | flat | 9250.0 | 47875.0 | 92.500 | 12847.3 | 0.00e0 |
| synthetic | 100 | 255/255 | 30 | scorer | 10750.0 | 82917.0 | 107.500 | 16314.5 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | lightgbm_c_api | 4542.0 | 8333.0 | 45.420 | 4608.1 | 0 (ref) |
| synthetic | 100 | 31/31 | 200 | bosk | 3750.0 | 7584.0 | 37.500 | 3686.8 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | lleaves | 584.0 | 1333.0 | 5.840 | 480.7 | 7.77e-16 |
| synthetic | 100 | 31/31 | 200 | quickscorer_rs | 2750.0 | 4208.0 | 27.500 | 2877.0 | 1.34e-8 (0/256 >tol) |
| synthetic | 100 | 31/31 | 200 | naive | 4604.5 | 5750.0 | 46.045 | 5615.0 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | flat | 3042.0 | 5084.0 | 30.420 | 3042.9 | 0.00e0 |
| synthetic | 100 | 31/31 | 200 | scorer | 2750.0 | 3750.0 | 27.500 | 2886.7 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | lightgbm_c_api | 4875.0 | 10000.0 | 48.750 | 6481.7 | 0 (ref) |
| synthetic | 100 | 31/31 | 30 | bosk | 4458.0 | 6708.0 | 44.580 | 4813.2 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | lleaves | 708.0 | 1208.0 | 7.080 | 816.4 | 1.33e-15 |
| synthetic | 100 | 31/31 | 30 | quickscorer_rs | 916.0 | 1375.0 | 9.160 | 1290.3 | 2.12e-8 (0/256 >tol) |
| synthetic | 100 | 31/31 | 30 | naive | 5458.0 | 6458.0 | 54.580 | 5116.2 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | flat | 3416.0 | 6959.0 | 34.160 | 3624.1 | 0.00e0 |
| synthetic | 100 | 31/31 | 30 | scorer | 1291.0 | 1625.0 | 12.910 | 1387.1 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | lightgbm_c_api | 259041.5 | 459333.0 | 129.521 | 314411.4 | 0 (ref) |
| synthetic | 2000 | 127/127 | 200 | bosk | 188458.0 | 275750.0 | 94.229 | 188187.8 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | lleaves | 78770.5 | 205417.0 | 39.385 | 89279.2 | 5.55e-15 |
| synthetic | 2000 | 127/127 | 200 | quickscorer_rs | 92834.0 | 327417.0 | 46.417 | 96377.1 | 1.57e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 200 | naive | 316250.0 | 547708.0 | 158.125 | 460700.7 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | flat | 177916.5 | 261250.0 | 88.958 | 172936.4 | 0.00e0 |
| synthetic | 2000 | 127/127 | 200 | scorer | 119500.0 | 138709.0 | 59.750 | 121036.6 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | lightgbm_c_api | 189167.0 | 227209.0 | 94.584 | 192039.6 | 0 (ref) |
| synthetic | 2000 | 127/127 | 30 | bosk | 123333.0 | 140125.0 | 61.666 | 123578.8 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | lleaves | 47625.0 | 80459.0 | 23.812 | 45403.5 | 7.55e-15 |
| synthetic | 2000 | 127/127 | 30 | quickscorer_rs | 62291.5 | 79667.0 | 31.146 | 59368.6 | 2.25e-8 (0/256 >tol) |
| synthetic | 2000 | 127/127 | 30 | naive | 224833.5 | 419666.0 | 112.417 | 217625.0 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | flat | 128167.0 | 213791.0 | 64.084 | 121621.7 | 0.00e0 |
| synthetic | 2000 | 127/127 | 30 | scorer | 87416.5 | 117292.0 | 43.708 | 83641.1 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | lightgbm_c_api | 577000.0 | 1806292.0 | 288.500 | 1156276.9 | 0 (ref) |
| synthetic | 2000 | 255/255 | 200 | bosk | 299333.0 | 582209.0 | 149.667 | 338154.5 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | lleaves | 237875.0 | 460916.0 | 118.938 | 269816.1 | 1.42e-14 |
| synthetic | 2000 | 255/255 | 200 | naive | 734791.5 | 1305750.0 | 367.396 | 673643.4 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | flat | 326708.5 | 1010416.0 | 163.354 | 301647.7 | 0.00e0 |
| synthetic | 2000 | 255/255 | 200 | scorer | 255542.0 | 376958.0 | 127.771 | 266520.8 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | lightgbm_c_api | 346459.0 | 496291.0 | 173.230 | 354552.8 | 0 (ref) |
| synthetic | 2000 | 255/255 | 30 | bosk | 209208.5 | 383625.0 | 104.604 | 210112.5 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | lleaves | 158791.5 | 333333.0 | 79.396 | 161450.4 | 1.15e-14 |
| synthetic | 2000 | 255/255 | 30 | naive | 439750.0 | 642250.0 | 219.875 | 467861.4 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | flat | 238417.0 | 423292.0 | 119.209 | 262282.0 | 0.00e0 |
| synthetic | 2000 | 255/255 | 30 | scorer | 192250.0 | 279416.0 | 96.125 | 201461.7 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | lightgbm_c_api | 86042.0 | 98458.0 | 43.021 | 85776.4 | 0 (ref) |
| synthetic | 2000 | 31/31 | 200 | bosk | 70083.0 | 80417.0 | 35.041 | 72192.0 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | lleaves | 27709.0 | 33083.0 | 13.854 | 27138.0 | 1.07e-14 |
| synthetic | 2000 | 31/31 | 200 | quickscorer_rs | 18709.0 | 22292.0 | 9.354 | 18464.4 | 1.47e-8 (0/256 >tol) |
| synthetic | 2000 | 31/31 | 200 | naive | 95459.0 | 113084.0 | 47.730 | 92727.7 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | flat | 62792.0 | 100792.0 | 31.396 | 60670.5 | 0.00e0 |
| synthetic | 2000 | 31/31 | 200 | scorer | 32959.0 | 40541.0 | 16.480 | 33830.8 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | lightgbm_c_api | 73375.0 | 84375.0 | 36.688 | 71911.9 | 0 (ref) |
| synthetic | 2000 | 31/31 | 30 | bosk | 57333.0 | 111583.0 | 28.666 | 54056.6 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | lleaves | 18792.0 | 24083.0 | 9.396 | 18878.9 | 1.02e-14 |
| synthetic | 2000 | 31/31 | 30 | quickscorer_rs | 11208.0 | 14125.0 | 5.604 | 11466.5 | 2.16e-8 (0/256 >tol) |
| synthetic | 2000 | 31/31 | 30 | naive | 79291.0 | 90458.0 | 39.645 | 79842.2 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | flat | 46625.0 | 61292.0 | 23.312 | 47156.5 | 0.00e0 |
| synthetic | 2000 | 31/31 | 30 | scorer | 18542.0 | 24125.0 | 9.271 | 18776.8 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | lightgbm_c_api | 58500.0 | 70292.0 | 117.000 | 57461.8 | 0 (ref) |
| synthetic | 500 | 127/127 | 200 | bosk | 45000.0 | 51583.0 | 90.000 | 45791.1 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | lleaves | 17166.0 | 20750.0 | 34.332 | 18559.4 | 3.11e-15 |
| synthetic | 500 | 127/127 | 200 | quickscorer_rs | 24750.0 | 30583.0 | 49.500 | 25627.0 | 1.57e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 200 | naive | 65584.0 | 78542.0 | 131.168 | 66308.9 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | flat | 45791.0 | 86458.0 | 91.582 | 45881.1 | 0.00e0 |
| synthetic | 500 | 127/127 | 200 | scorer | 27208.0 | 32833.0 | 54.416 | 28805.6 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | lightgbm_c_api | 52333.0 | 61708.0 | 104.666 | 58300.2 | 0 (ref) |
| synthetic | 500 | 127/127 | 30 | bosk | 35250.0 | 43250.0 | 70.500 | 35119.2 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | lleaves | 13333.0 | 16458.0 | 26.666 | 12571.4 | 3.55e-15 |
| synthetic | 500 | 127/127 | 30 | quickscorer_rs | 15666.0 | 19875.0 | 31.332 | 16047.5 | 2.25e-8 (0/256 >tol) |
| synthetic | 500 | 127/127 | 30 | naive | 57770.5 | 66750.0 | 115.541 | 57786.0 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | flat | 35500.0 | 41500.0 | 71.000 | 35584.1 | 0.00e0 |
| synthetic | 500 | 127/127 | 30 | scorer | 19375.0 | 24083.0 | 38.750 | 19307.4 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | lightgbm_c_api | 75541.0 | 93125.0 | 151.082 | 78673.7 | 0 (ref) |
| synthetic | 500 | 255/255 | 200 | bosk | 55208.0 | 63959.0 | 110.416 | 56753.9 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | lleaves | 20750.0 | 25125.0 | 41.500 | 22007.0 | 3.11e-15 |
| synthetic | 500 | 255/255 | 200 | naive | 71041.0 | 80625.0 | 142.082 | 71957.0 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | flat | 52709.0 | 60417.0 | 105.418 | 52699.3 | 0.00e0 |
| synthetic | 500 | 255/255 | 200 | scorer | 57167.0 | 64750.0 | 114.334 | 57296.5 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | lightgbm_c_api | 75916.0 | 87625.0 | 151.832 | 76224.8 | 0 (ref) |
| synthetic | 500 | 255/255 | 30 | bosk | 51708.0 | 59542.0 | 103.416 | 51510.1 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | lleaves | 17709.0 | 21500.0 | 35.418 | 18290.8 | 7.55e-15 |
| synthetic | 500 | 255/255 | 30 | naive | 79625.0 | 110625.0 | 159.250 | 85104.1 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | flat | 54625.0 | 81625.0 | 109.250 | 57080.6 | 0.00e0 |
| synthetic | 500 | 255/255 | 30 | scorer | 41250.0 | 52250.0 | 82.500 | 41231.2 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | lightgbm_c_api | 27666.0 | 31542.0 | 55.332 | 27154.8 | 0 (ref) |
| synthetic | 500 | 31/31 | 200 | bosk | 23417.0 | 28625.0 | 46.834 | 23333.7 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | lleaves | 10625.0 | 13083.0 | 21.250 | 10442.5 | 3.11e-15 |
| synthetic | 500 | 31/31 | 200 | quickscorer_rs | 8167.0 | 10166.0 | 16.334 | 7698.1 | 1.44e-8 (0/256 >tol) |
| synthetic | 500 | 31/31 | 200 | naive | 29708.0 | 36292.0 | 59.416 | 31118.7 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | flat | 20792.0 | 29250.0 | 41.584 | 20484.4 | 0.00e0 |
| synthetic | 500 | 31/31 | 200 | scorer | 9083.0 | 13250.0 | 18.166 | 9263.7 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | lightgbm_c_api | 27833.5 | 124666.0 | 55.667 | 27460.4 | 0 (ref) |
| synthetic | 500 | 31/31 | 30 | bosk | 20250.0 | 26417.0 | 40.500 | 21057.0 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | lleaves | 7625.0 | 9542.0 | 15.250 | 7152.3 | 4.88e-15 |
| synthetic | 500 | 31/31 | 30 | quickscorer_rs | 3875.0 | 4875.0 | 7.750 | 3842.9 | 2.16e-8 (0/256 >tol) |
| synthetic | 500 | 31/31 | 30 | naive | 32709.0 | 39334.0 | 65.418 | 32115.7 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | flat | 17500.0 | 22000.0 | 35.000 | 17030.1 | 0.00e0 |
| synthetic | 500 | 31/31 | 30 | scorer | 5209.0 | 6667.0 | 10.418 | 5192.1 | 0.00e0 |

## Notes

- `Median (ns)`, `p99 (ns)`, and `ns / tree` are computed from the same single-row overhead-subtracted `Instant` sample distribution via `support::report()` and are subject to the host timer tick quantization (`41 ns`). `Criterion median (ns)` is a fresh adaptive-batching cross-check written by Criterion during this invocation.
- Naive, Flat and Scorer must match every LightGBM raw score bit for bit.
- `f64` baselines (`bosk`, `lleaves`) must match `lightgbm_c_api` raw scores within mixed tolerance `1e-11 * max(|ref|, 1.0)` on every evaluation row.
- `quickscorer_rs` uses `f32` inputs, thresholds and leaf values and supports at most `128` leaves per tree. Agreement against LightGBM `f64` raw scores uses a per-row mixed tolerance of `1e-3 * max(|ref|, 1.0)` (absolute `1e-3` for `|ref| <= 1.0`, relative `1e-3` for `|ref| > 1.0`), a median mixed tolerance of `1e-4 * max(median(|ref|), 1.0)`, and a hard cap of at most `2` divergent rows per case. Across 13 eligible cases (3186 total rows), 0 rows exceeded the per-row mixed tolerance.
- `bosk` 0.1.0 has no raw-score API; for binary models its in-memory header is normalized to `objective=regression` so all engines execute raw-score traversal.
