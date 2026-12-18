//! Generate a standalone scorer for a fixed numerical LightGBM model.
//!
//! Run `cargo run --release --example mask_trees -- model.txt > scorer.rs`.
//! Include the result with `mod scorer;` and regenerate it when the model changes.
//!
//! Following QuickScorer, number leaves in left-to-right depth-first order.
//! Each right decision clears the left subtree's bits, even at an unreached
//! split. The first surviving bit selects the winning leaf. A sweep over each
//! feature's sorted cuts builds cumulative masks by rank, with separate rows
//! for NaN and near-zero inputs. Prediction intersects one row per used feature.
//!
//! Mask storage grows with tree count times the total number of rank and
//! special rows. Each mask takes 16 bits if every tree has at most 16 leaves,
//! otherwise 32 bits. Models exceeding 32 leaves per tree or the generated
//! size budget are rejected. This tradeoff suits small ensembles.

/// Parse a model and emit safe, dependency-free Rust or return a diagnostic.
///
/// The generated `pub fn predict_raw(row: &[f64]) -> Option<f64>` sums exact
/// leaf values in tree order. `pub fn predict(row: &[f64]) -> Option<f64>`
/// applies the objective. Both return `None` for an incorrect row width.
pub fn generate(_text: &str) -> Result<String, String> {
    unimplemented!()
}

/// Read one model path and write the generated Rust module to stdout.
#[cfg_attr(test, allow(dead_code))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    unimplemented!()
}
