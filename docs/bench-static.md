# Static scorer comparisons

Planned invocation from the checkout root for a directory of small benchmark cases

```sh
python3 scripts/bench_static.py --bench-dir target/small-cases -- --test
```

Each case subdirectory needs `case.json`, `model.txt` and `rows.csv` as described
in the [benchmark guide](../benches/README.md). The full study needs the same
native competitors. Remove `-- --test` for Criterion measurements. Compilation
cost grows with model size. Only supply `--block-trees N` before the separator
if the checked-out generator supports it.

The driver owns `SPINNEY_BENCH_STATIC_REGISTRY`. It names trusted Rust code.
Never point it at case files. Leave it unset for ordinary Cargo runs.
