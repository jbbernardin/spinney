use crate::{Error, Predictor};

/// The engine retained after calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// Adjacent sibling pairs.
    Flat,
    /// Multiword leaf masks.
    Scorer,
    /// Exact feature ranks and interleaved tree traversal.
    Ranked,
}

/// Selects one of [`crate::Flat`], [`crate::Scorer`] and [`crate::Ranked`] at load time.
///
/// Supply representative calibration rows independent of the evaluation set.
/// The choice can vary with system load. Only the winner is retained.
/// Prediction performs no timing or allocation.
///
/// ```
/// use spinney::{Calibrated, Predictor};
///
/// let text = std::fs::read_to_string("tests/fixtures/binary_basic/model.txt")?;
/// let model = Calibrated::new(&text, &[&[0.3, -0.5, 1.2, 0.7]])?;
/// let probability = model.predict(&[1.0, 0.0, -0.5, 0.2])?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Calibrated {
    _private: (),
}

impl Calibrated {
    /// Compare median times over repeated warm samples, rotating engine order
    /// on a bounded subset of rows. Empty calibration prefers [`Engine::Flat`].
    ///
    /// Returns [`Error::Model`] for malformed or unsupported models and
    /// [`Error::RowWidthMismatch`] for any incorrect width, even outside the sample.
    pub fn new(_text: &str, _rows: &[&[f64]]) -> Result<Self, Error> {
        unimplemented!()
    }

    /// Report the engine selected at construction.
    pub fn engine(&self) -> Engine {
        unimplemented!()
    }
}

impl Predictor for Calibrated {
    /// Validate the row width and sum leaf values in tree order.
    fn predict_raw(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }

    /// Apply the model objective once to the raw score.
    fn predict(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }
}
