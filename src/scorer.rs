//! Single-row inference using multiword leaf masks.

use std::str::FromStr;

use crate::{Error, Predictor};

/// A QuickScorer-style ensemble with no fixed limit on leaves per tree.
///
/// Loading prepares the masks so that prediction needs no heap allocation.
pub struct Scorer {
    _private: (),
}

impl FromStr for Scorer {
    type Err = Error;

    /// Prepare a scorer from a numerical LightGBM text model.
    /// Return an error for invalid models or unsupported features.
    fn from_str(_model: &str) -> Result<Self, Self::Err> {
        unimplemented!()
    }
}

impl Predictor for Scorer {
    /// Select one leaf per tree and sum its value in model order.
    fn predict_raw(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }

    /// Apply the loaded objective to the raw score.
    fn predict(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }
}
