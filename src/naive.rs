use crate::{Error, Predictor};
use std::str::FromStr;

/// A baseline predictor that walks each tree's original node arrays.
#[derive(Debug)]
pub struct Naive {
    _private: (),
}

impl FromStr for Naive {
    type Err = Error;

    /// Loads a LightGBM text model, rejecting invalid or unsupported models.
    fn from_str(_text: &str) -> Result<Self, Self::Err> {
        todo!("load the model for Naive")
    }
}

impl Predictor for Naive {
    fn predict_raw(&self, _row: &[f64]) -> Result<f64, Error> {
        todo!("traverse numerical trees and sum leaf values in order")
    }

    fn predict(&self, _row: &[f64]) -> Result<f64, Error> {
        todo!("apply the model objective to the raw score")
    }
}
