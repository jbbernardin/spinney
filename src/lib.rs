//! Single-row prediction for LightGBM models.

mod scorer;

pub use scorer::Scorer;

/// A model loading or prediction error.
#[derive(Debug)]
pub struct Error {
    _private: (),
}

impl std::fmt::Display for Error {
    /// Describe the model or input problem.
    fn fmt(&self, _formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        unimplemented!()
    }
}

impl std::error::Error for Error {}

/// Allocation-free inference for one row in model feature order.
pub trait Predictor {
    /// Return the sum of the selected leaf values before transformation.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error>;

    /// Return the regression score or binary probability.
    fn predict(&self, row: &[f64]) -> Result<f64, Error>;
}

pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}
