//! Single-row inference for numerical LightGBM models.

#![forbid(unsafe_code)]

mod naive;

pub use naive::Naive;

/// An error loading a model or scoring a row of the wrong width.
#[derive(Debug)]
pub struct Error {
    _private: (),
}

/// Scores one row in model feature order without allocating.
pub trait Predictor {
    /// Sums leaf values in tree order, before the objective transform.
    ///
    /// Returns an error if the row width differs from the model's feature count.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error>;

    /// Returns the regression score or binary probability for one row.
    ///
    /// Returns an error if the row width differs from the model's feature count.
    fn predict(&self, row: &[f64]) -> Result<f64, Error>;
}
