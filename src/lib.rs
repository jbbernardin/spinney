//! Single-row inference for LightGBM models.

mod flat;
pub use flat::Flat;

/// A model loading or row prediction failure.
#[derive(Debug)]
pub struct Error {
    _private: (),
}

/// Allocation-free prediction for a single row in model feature order.
pub trait Predictor {
    /// Return the sum of leaf values or an error for an undersized row.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error>;

    /// Return the regression score or binary probability, checking row width.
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
