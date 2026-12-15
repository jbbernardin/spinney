use crate::{Error, Predictor};
use std::str::FromStr;

/// A numerical ensemble with compact nodes and adjacent sibling pairs.
///
/// Construction prepares the traversal layout so predictions need no heap storage.
#[derive(Debug)]
pub struct Flat {
    _private: (),
}

impl FromStr for Flat {
    type Err = Error;

    /// Load a LightGBM text model and flatten its trees in prediction order.
    /// Reject malformed or unsupported models before evaluating any rows.
    fn from_str(_text: &str) -> Result<Self, Self::Err> {
        unimplemented!("Flat::from_str")
    }
}

impl Predictor for Flat {
    /// Accumulate the selected leaf values in tree order using f64 arithmetic.
    fn predict_raw(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!("Flat::predict_raw")
    }

    /// Apply the model's objective to the accumulated raw score.
    fn predict(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!("Flat::predict")
    }
}
