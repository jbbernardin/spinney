//! Single-row inference for numerical LightGBM text models (`model.txt`).
//!
//! Load the model once with `text.parse::<Flat>()`, or choose another engine.
//! [`Flat`] stores adjacent children in aligned pairs. [`Naive`] walks the
//! original split arrays. [`Scorer`] uses multiword masks to eliminate leaves.
//! [`Ranked`] compares exact feature ranks across groups of eight trees.
//! [`Calibrated::new`] uses representative rows to choose between Flat,
//! Scorer and Ranked at load time. Empty calibration prefers Flat.
//! All implement [`Predictor`] and score rows without heap allocation.
//! To inspect column order, parse a [`Model`] and
//! read [`Model::feature_names`].
//!
//! [`Predictor::predict_raw`] sums leaf values in tree order. Use
//! [`Predictor::predict`] for the regression value or binary probability.
//! Each method traverses the model once.
//!
//! # Supported models
//!
//! - Numerical splits, including LightGBM's `None`, `Zero`, and `NaN`
//!   missing-value modes.
//! - Objectives: `regression` (identity transform) and `binary` (sigmoid
//!   transform, with `sigmoid:<value>` parameter).
//!
//! # Errors
//!
//! Loading a malformed model or a model that uses out-of-scope features
//! (categorical splits, multiclass, ranking, linear trees, `average_output`,
//! or unsupported objectives) returns an [`Error`] from [`std::str::FromStr`].
//! Passing a row whose length differs from the model's feature count returns
//! an [`Error`] from [`Predictor::predict_raw`] and [`Predictor::predict`].
//!
//! # Example
//!
//! ```
//! use spinney::{Naive, Predictor};
//! use std::str::FromStr;
//!
//! let model_txt = "\
//! tree
//! version=v4
//! num_class=1
//! num_tree_per_iteration=1
//! label_index=0
//! max_feature_idx=1
//! objective=binary sigmoid:1
//! feature_names=x y
//! feature_infos=[-10:10] [-10:10]
//!
//! Tree=0
//! num_leaves=2
//! num_cat=0
//! split_feature=0
//! threshold=0.5
//! decision_type=2
//! left_child=-1
//! right_child=-2
//! leaf_value=-1.0 1.0
//! is_linear=0
//! shrinkage=1
//!
//! end of trees
//! ";
//!
//! let predictor = Naive::from_str(model_txt)?;
//! let raw = predictor.predict_raw(&[0.25, 0.0])?;
//! let prob = predictor.predict(&[0.25, 0.0])?;
//! assert_eq!(raw, -1.0);
//! assert!((prob - (1.0 / (1.0 + 1.0_f64.exp()))).abs() < 1e-12);
//! # Ok::<(), spinney::Error>(())
//! ```

#![forbid(unsafe_code)]

mod calibrated;
mod flat;
mod model;
mod naive;
mod parser;
mod ranked;
mod scorer;

pub use calibrated::{Calibrated, Engine};
pub use flat::Flat;
pub use model::{Child, MissingType, Model, Objective, ParseError, Split, Tree};
pub use naive::Naive;
pub use ranked::Ranked;
pub use scorer::Scorer;

use std::fmt;

/// An error loading a model or scoring a row of the wrong width.
///
/// Returned by [`std::str::FromStr`] when a LightGBM text model is malformed
/// or uses an out-of-scope feature, and by [`Predictor::predict_raw`] or
/// [`Predictor::predict`] when the input row length does not match the model's
/// feature count.
#[derive(Debug)]
pub enum Error {
    /// The parser rejected a malformed or unsupported model.
    Model(ParseError),
    /// The input row must match the feature count, including unused columns.
    RowWidthMismatch {
        /// Number of features declared in the model header.
        expected: usize,
        /// Number of values in the supplied row.
        actual: usize,
    },
}

impl Error {
    pub(crate) fn row_width(expected: usize, actual: usize) -> Self {
        Self::RowWidthMismatch { expected, actual }
    }
}

impl From<ParseError> for Error {
    fn from(error: ParseError) -> Self {
        Self::Model(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowWidthMismatch { expected, actual } => {
                write!(f, "expected row of width {expected}, got {actual}")
            }
            Self::Model(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(error) => Some(error),
            Self::RowWidthMismatch { .. } => None,
        }
    }
}

// LightGBM widens the float32 constant kZeroThreshold to double.
pub(crate) const ZERO_THRESHOLD: f64 = 1e-35_f32 as f64;

impl Objective {
    pub(crate) fn apply(&self, raw: f64) -> f64 {
        match self {
            Self::Regression => raw,
            Self::Binary { sigmoid } => 1.0 / (1.0 + (-sigmoid * raw).exp()),
        }
    }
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
