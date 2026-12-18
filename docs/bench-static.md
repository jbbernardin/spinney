# Static scorer comparisons

`scripts/bench_static.py` adds a `generated` row to the official baselines
harness. That row is the Rust that `examples/static_trees.rs` emits for each
model. It is measured in the same run as the Spinney engines and the external
competitors. The default `cargo bench --bench baselines` run does not change.

## Usage

From the checkout root, with a directory of small benchmark cases:

```sh
python3 scripts/bench_static.py --bench-dir target/small-cases -- --test
```

Each case subdirectory needs `case.json`, `model.txt` and `rows.csv` as described
in the [benchmark guide](../benches/README.md). Subdirectories without
`case.json` are ignored, as in the harness. Everything after `--` is passed
unchanged to `cargo bench --bench baselines`. Drop `-- --test` to get
Criterion measurements, or pass a Criterion filter there.

`--block-trees N` is forwarded to the generator only when you supply it. Only
use it if the checked-out `static_trees` accepts that flag. The value is
recorded in the report's generator settings.

## What the driver does

1. Builds the `static_trees` example once with `cargo build --release`.
2. For each case, copies `model.txt` into a private temporary directory and
   runs the generator on that copy.
3. Writes a temporary Rust registry. It binds the exact bytes of each copy,
   as an escaped byte string, to that case's generated `predict_raw`.
4. Runs `cargo bench --bench baselines` once, with `SPINNEY_BENCH_DIR` set to
   the case directory and `SPINNEY_BENCH_STATIC_REGISTRY` set to the registry.
5. Deletes the registry and returns the bench exit status.

The build script of `benches/provenance` copies the registry into its
`OUT_DIR`. When the variable is unset it writes an empty fallback. It
reruns when the variable or the registry file changes, so later ordinary
builds return to the default study. A set variable that names a missing file
fails the build.

## Guarantees

- With the registry present, every case runs the full study: LightGBM,
  `bosk`, `lleaves`, `quickscorer_rs` when its leaf limit allows, all Spinney
  engines and `generated`. A missing competitor fails the run.
- `generated` is resolved only when the `model.txt` read by the harness has
  exactly the bytes that were generated. Any edit after generation makes the
  case fail rather than timing a stale scorer.
- Raw scores must match LightGBM bit for bit on every evaluation row before
  timing. The report lists the generator settings, and gives median, p99,
  ns per tree and the Criterion median, like every other row.

## Limitations

- Compile time and code size grow with total leaves. Use small models only.
- Generated code is compiled into the bench binary, so `generated` gets
  whole-program optimization that runtime engines cannot. Load and compile
  cost are not part of its timings.
- The registry is trusted Rust. The driver owns `SPINNEY_BENCH_STATIC_REGISTRY`,
  so never point it at case files and leave it unset for ordinary Cargo runs.
  The driver never executes or compiles files from case directories. Only
  generator stdout and escaped model bytes enter the registry.
- Native competitors (LightGBM and `lleaves`) must be installed, as for the
  default study.
