# spinney

Spinney runs single-row inference on trained LightGBM models in pure Rust.
Load a model once and score each event as it arrives. Prediction performs no
heap allocation, and the library has no runtime dependencies.

**Pre-alpha** · Rust 1.85 or later · Edition 2024

## Usage

This example uses the [binary classification fixture](tests/fixtures/binary_basic)
from the repository. Run it from the repository root or change the path to
your own LightGBM text model.

```rust
use spinney::{Flat, Predictor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string("tests/fixtures/binary_basic/model.txt")?;
    let model = text.parse::<Flat>()?;
    let row = [-1.537125000762577, -0.5634409202559099, 3.15755133576451, 1.8749168078348633];

    let raw = model.predict_raw(&row)?;
    let probability = model.predict(&row)?;
    println!("raw = {raw}, probability = {probability}");
    Ok(())
}
```

For this row the raw score is about `-1.5133` and the probability is about
`0.18045`. Each call traverses the ensemble, so call only the method you need
in a latency-sensitive loop.

Pass a `&[f64]` in training column order. Include unused columns. A shorter
or longer row returns `Error::RowWidthMismatch`. To inspect the expected
column order, parse the text as `spinney::Model` and read `feature_names`.

## Supported models

Spinney reads numerical LightGBM text models saved with `save_model`.
For regression, `predict` returns the raw sum. For binary classification,
it applies the model's sigmoid once to that sum. A constant tree contributes
its single leaf value.

A numerical split goes left on equality. The dense input path treats
magnitudes at or below LightGBM's zero threshold (`1e-35_f32` widened to
`f64`) as zero. Each split also specifies how to handle missing values.

| Missing mode | Rule |
| --- | --- |
| `None` | Compare NaN as zero. |
| `Zero` | Route zero and NaN to the default child. |
| `NaN` | Route NaN to the default child and compare zero normally. |

Loading rejects categorical splits, linear trees, multiclass models,
ranking and custom objectives, and models that require `average_output`.
See the [format notes](docs/lightgbm-format.md) for the supported fields.

## Design

The engines implement the same `Predictor` trait. Choose the layout when
parsing the model. All engines sum `f64` leaf values in file order.

### Naive

`Naive` keeps the parser's split and leaf arrays. At each node it checks
one feature and follows the selected child until it reaches a leaf. This
direct tree walk is the reference implementation.

### Flat

`Flat` packs a threshold or leaf value, a child index and split metadata
into a 16-byte node. It places siblings in an aligned 32-byte pair so both
children fit in one 64-byte cache line. It builds this layout at load time.

### Scorer

`Scorer` groups splits by feature and visits the right subtree first for
thresholds below that feature's median cut. Each comparison that rules out
the first subtree clears its leaf bits. The first remaining bit in traversal order
selects the leaf. Multiple words represent larger trees, so the same method
works beyond 128 leaves.

### Ranked

Use `text.parse::<spinney::Ranked>()?` to compare each input with the
distinct thresholds for its feature once per row. Each split then compares
integer ranks. This preserves exact threshold ties. The compact layout
handles up to 256 used features and 255 distinct cuts per feature, with
16-bit offsets within each tree. For other layouts or special missing
modes, Ranked falls back to Flat or Naive.

### Calibrated

When you have representative rows, use
`spinney::Calibrated::new(&text, &calibration_rows)?` with a slice of
`&[f64]` rows. It times Flat, Scorer and the compact Ranked engine when
available. It retains the winner and exposes the choice through `engine()`.
This adds startup time and temporarily holds multiple layouts. Use separate
rows for measuring performance. Empty calibration prefers Flat.

The benchmark tables below describe the original three-engine study.

### Compiled masks for small fixed models

[mask_trees](examples/mask_trees.rs) generates a standalone Rust scorer for
models with at most 32 leaves per tree, subject to a table size limit. It
intersects one mask row per used feature. This favors narrow inputs. Use
[`bench_static.py --mask`](docs/bench-static.md) to measure a fixed model
against the same native baselines.

The opt-in `--bucketed` flag replaces the chain of dependent halving loads
for a feature with one affine bucket lookup and up to two exact threshold
comparisons. Each table holds at most 512 buckets of 24 bytes, so the
scorer grows and may evict more cache. Features with crowded thresholds or
unsafe ranges keep the halving search. Decisions still use the original
thresholds, so outputs are unchanged. Whether it is faster depends on the
model and rows, so measure before adopting it.

## Correctness

The [fixture generator](scripts/generate_fixtures.py) reloads each saved
model with the official LightGBM Python package. The Rust tests compare
raw scores bit for bit and transformed outputs to a relative tolerance of
`1e-12`. The [six fixtures](tests/fixtures) cover regression, binary
classification, single-leaf and 255-leaf trees, all three missing modes,
signed zeros, infinities and inputs exactly on split thresholds.

Run `cargo test` for the Rust checks. To verify that the checked-in fixtures
can be regenerated byte for byte, follow the Python and OpenMP setup in
the generator's docstring.

## Benchmark methodology

The [benchmark harness](benches/README.md) measures warmed single-row raw
predictions. It excludes loading and compilation. Each synthetic model
combines 100, 500 or 2,000 trees with 31, 127 or 255 leaves and 30 or 200
features. The public Breast Cancer Wisconsin dataset adds a binary
classification workload.

For each case, compare the engines in the same run on one machine with
the LightGBM C API, `bosk`, `lleaves` and, up to 128 leaves,
`quickscorer-rs`. Before timing, the harness checks Spinney's raw scores
against LightGBM bit for bit on every evaluation row. The external adapters
use [separate tolerances](benches/README.md#methodology), including a
wider tolerance for the `f32` QuickScorer implementation.

The harness cycles through rows after a warmup pass and subtracts the
median cost of back-to-back timer reads from each sample. The table uses
the median and nearest-rank p99 of these individually timed calls.
Nanoseconds per tree equal the median divided by the tree count.
Criterion also estimates the median using batches of calls. That separate
estimate helps check short timings where timer resolution matters.

The [full report](benches/scorer-results.md) includes reproduction commands,
adapter versions, compiler flags and all 127 measurements. Run
`scorer-20261217-125137` used an Apple M3 CPU running macOS (Darwin 25.6.0 arm64),
`rustc 1.100.1` with release optimization level 3 and no extra Rust flags.
Each entry summarizes 5,000 individual predictions.

## Results

Three workloads from the same run illustrate small, medium and large
ensembles. Rows are sorted by median within each workload. The 255-leaf
workload exceeds the limit of quickscorer-rs.

| Dataset | Trees | Leaves | Features | Engine | Median (ns) | p99 (ns) | ns/tree |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Wisconsin | 100 | 31 | 30 | lleaves | 291.0 | 375.0 | 2.910 |
| Wisconsin | 100 | 31 | 30 | quickscorer-rs | 625.0 | 1250.0 | 6.250 |
| Wisconsin | 100 | 31 | 30 | Flat | 833.0 | 1625.0 | 8.330 |
| Wisconsin | 100 | 31 | 30 | Scorer | 1166.0 | 2958.0 | 11.660 |
| Wisconsin | 100 | 31 | 30 | bosk | 1500.0 | 6833.0 | 15.000 |
| Wisconsin | 100 | 31 | 30 | LightGBM C API | 3250.0 | 5875.0 | 32.500 |
| Wisconsin | 100 | 31 | 30 | Naive | 5166.0 | 18500.0 | 51.660 |
| Synthetic | 500 | 127 | 30 | lleaves | 13333.0 | 16458.0 | 26.666 |
| Synthetic | 500 | 127 | 30 | quickscorer-rs | 15666.0 | 19875.0 | 31.332 |
| Synthetic | 500 | 127 | 30 | Scorer | 19375.0 | 24083.0 | 38.750 |
| Synthetic | 500 | 127 | 30 | bosk | 35250.0 | 43250.0 | 70.500 |
| Synthetic | 500 | 127 | 30 | Flat | 35500.0 | 41500.0 | 71.000 |
| Synthetic | 500 | 127 | 30 | LightGBM C API | 52333.0 | 61708.0 | 104.666 |
| Synthetic | 500 | 127 | 30 | Naive | 57770.5 | 66750.0 | 115.541 |
| Synthetic | 2000 | 255 | 200 | lleaves | 237875.0 | 460916.0 | 118.938 |
| Synthetic | 2000 | 255 | 200 | Scorer | 255542.0 | 376958.0 | 127.771 |
| Synthetic | 2000 | 255 | 200 | bosk | 299333.0 | 582209.0 | 149.667 |
| Synthetic | 2000 | 255 | 200 | Flat | 326708.5 | 1010416.0 | 163.354 |
| Synthetic | 2000 | 255 | 200 | LightGBM C API | 577000.0 | 1806292.0 | 288.500 |
| Synthetic | 2000 | 255 | 200 | Naive | 734791.5 | 1305750.0 | 367.396 |

## Discussion

Using individually timed predictions, Flat had a lower median than Naive
on all 19 workloads. Scorer had the lowest median of the three Spinney
engines on 14 workloads, including all
six synthetic cases with 2,000 trees. Flat led on the other five, including
the Wisconsin model. For that model Flat took 833 ns per row at the median,
compared with 1,166 ns for Scorer.

The external comparisons depend on the model. Scorer beat the LightGBM
C API on 18 of 19 workloads, bosk on 15 and lleaves on three. The
single-precision quickscorer-rs baseline had a lower median on 12 of 13
eligible workloads and tied Scorer on one at 2,750 ns. Scorer beat it once
under batched Criterion timing. With that timing method, Scorer also
beat LightGBM on 17 workloads and lleaves on four. Small differences
near the 41 ns timer resolution deserve caution.

These results cover warmed predictions on one machine. Measure your own
model and row distribution, especially if p99 latency, model loading or
the cost of compiling a model with lleaves matters to your application.

## License

Choose either the [MIT License](LICENSE-MIT) or the
[Apache License 2.0](LICENSE-APACHE).
