use crate::{Child, Error, MissingType, Model, Predictor, Tree, ZERO_THRESHOLD};
use std::str::FromStr;

/// A baseline predictor that walks each tree's original node arrays in tree
/// order using safe Rust and no heap allocation during prediction.
///
/// Load a LightGBM text model with [`FromStr::from_str`](std::str::FromStr::from_str)
/// and score rows via [`Predictor`].
#[derive(Debug)]
pub struct Naive {
    model: Model,
}

impl FromStr for Naive {
    type Err = Error;

    /// Loads a LightGBM text model, rejecting invalid or unsupported models.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let model = text.parse()?;
        Ok(Self { model })
    }
}

impl Predictor for Naive {
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        if row.len() != self.model.feature_names.len() {
            return Err(Error::row_width(self.model.feature_names.len(), row.len()));
        }

        let mut sum = 0.0_f64;
        for tree in &self.model.trees {
            sum += predict_tree(tree, row);
        }
        Ok(sum)
    }

    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        let raw = self.predict_raw(row)?;
        Ok(self.model.objective.apply(raw))
    }
}

#[inline]
fn predict_tree(tree: &Tree, row: &[f64]) -> f64 {
    if tree.splits.is_empty() {
        return tree.leaf_values[0];
    }

    let mut node = 0;
    loop {
        let split = &tree.splits[node];
        let value = normalize_near_zero(row[split.feature]);
        let left = match split.missing {
            MissingType::None if value.is_nan() => 0.0 <= split.threshold,
            MissingType::Zero if value.is_nan() || value == 0.0 => split.default_left,
            MissingType::NaN if value.is_nan() => split.default_left,
            _ => value <= split.threshold,
        };
        match if left { &split.left } else { &split.right } {
            Child::Split(index) => node = *index,
            Child::Leaf(index) => return tree.leaf_values[*index],
        }
    }
}

// Matches LightGBM's dense-row C API (`RowPairFunctionFromDenseMatrix`), which
// omits values with `|v| <= kZeroThreshold` when filling its zeroed buffer, so
// they reach `Tree::NumericalDecision` as exact `0.0`. `NaN` is preserved.
#[inline]
fn normalize_near_zero(value: f64) -> f64 {
    if value.abs() <= ZERO_THRESHOLD {
        0.0
    } else {
        value
    }
}
