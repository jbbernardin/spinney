# spinney

Low-latency single-row inference for LightGBM models in pure Rust.

## Status

**Pre-alpha.** This repository currently contains project scaffolding only. Model
loading and inference engines are not implemented yet.

## Planned Scope

- Load LightGBM text models (`model.txt` produced by `save_model`).
- Single-row (`&[f64]`) raw and transformed predictions with no heap allocation
  on the prediction path.
- Numerical splits with LightGBM missing-value handling.
- Regression (identity) and binary (sigmoid) objectives.
- Multiple traversal engines behind a common trait, with no leaf-count limit.
- Zero runtime dependencies in the core crate.

## Requirements

- Rust 1.85 or later (edition 2024).

## License

Dual-licensed under either:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.
