//! Generate a standalone Rust scorer for a fixed, small numerical LightGBM model.
//!
//! Run `cargo run --release --example static_trees -- model.txt > scorer.rs`
//! and include the file with `mod scorer;`. Regenerate it when the model changes.
//! Large ensembles can be expensive to compile. Excessive depth may be rejected.

/// Parse model text with `spinney::Model` and emit safe, self-contained Rust.
///
/// The generated `pub fn predict_raw(row: &[f64]) -> Option<f64>` sums trees
/// in file order. `pub fn predict(row: &[f64]) -> Option<f64>` also applies the
/// objective. Both return `None` unless the row includes every training column
/// and no extra columns. Invalid or unsupported models return a diagnostic.
pub fn generate(_text: &str) -> Result<String, String> {
    unimplemented!()
}

/// Read one model path and write generated source to stdout.
#[cfg_attr(test, allow(dead_code))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    unimplemented!()
}
