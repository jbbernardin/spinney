use crate::{Error, Predictor};
use std::str::FromStr;

/// Scores numerical trees using exact feature ordinals, falling back to
/// [`crate::Flat`] or [`crate::Naive`] when a model cannot use the compact layout.
///
/// At load time each split column receives a sorted list of its distinct
/// thresholds. Per row, every such column is ranked once by counting the
/// thresholds strictly below its normalized value, so a split goes right
/// exactly when that count exceeds the threshold's own rank. Trees are then
/// walked eight at a time using 4-byte nodes. Prediction uses a fixed
/// 256-byte stack buffer and performs no heap allocation.
///
/// The compact layout requires every split to use the `None` missing mode,
/// at most 256 distinct split columns, at most 255 distinct thresholds per
/// column and at most 32,767 splits per tree. Other models load as [`crate::Flat`],
/// or as [`crate::Naive`] when they exceed Flat's own representation limits, and
/// produce the same results.
///
/// # Example
///
/// ```
/// use spinney::{Predictor, Ranked};
/// use std::str::FromStr;
///
/// let model_text = "\
/// tree
/// version=v4
/// num_class=1
/// num_tree_per_iteration=1
/// max_feature_idx=1
/// objective=regression
/// feature_names=x y
///
/// Tree=0
/// num_leaves=2
/// num_cat=0
/// split_feature=0
/// threshold=1.5
/// decision_type=2
/// left_child=-1
/// right_child=-2
/// leaf_value=-1.0 2.5
/// is_linear=0
/// shrinkage=1
///
/// end of trees
/// ";
///
/// let predictor = Ranked::from_str(model_text)?;
/// assert_eq!(predictor.predict_raw(&[1.0, 0.0])?, -1.0);
/// assert_eq!(predictor.predict(&[2.0, 0.0])?, 2.5);
/// # Ok::<(), spinney::Error>(())
/// ```
#[derive(Debug)]
pub struct Ranked {
    _private: (),
}

impl FromStr for Ranked {
    type Err = Error;

    /// Load a numerical model, preserving parser errors for unsupported inputs.
    fn from_str(_text: &str) -> Result<Self, Self::Err> {
        unimplemented!()
    }
}

impl Predictor for Ranked {
    /// Validate the row width and sum leaf values in tree order.
    fn predict_raw(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }

    /// Apply the model objective once to the raw score.
    fn predict(&self, _row: &[f64]) -> Result<f64, Error> {
        unimplemented!()
    }
}
