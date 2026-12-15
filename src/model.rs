use std::{error::Error, fmt, str::FromStr};

/// A single-output ensemble loaded from LightGBM's text format.
#[derive(Debug)]
pub struct Model {
    /// Feature names in input column order, including unused features.
    pub feature_names: Vec<String>,
    /// Transformation specified by the model header.
    pub objective: Objective,
    /// Trees in file order.
    pub trees: Vec<Tree>,
}

/// Supported output transformations.
#[derive(Debug, PartialEq)]
pub enum Objective {
    /// Identity transformation.
    Regression,
    /// Binary classification with a positive, finite sigmoid scale.
    Binary {
        /// Multiplier applied to the raw score before the logistic function.
        sigmoid: f64,
    },
}

/// A numerical tree with separate split and leaf indices.
#[derive(Debug)]
pub struct Tree {
    /// Split zero is the root unless the tree has only one leaf.
    pub splits: Vec<Split>,
    /// Serialized contributions in leaf order, already scaled by LightGBM.
    pub leaf_values: Vec<f64>,
    /// Training shrinkage, retained as metadata.
    pub shrinkage: f64,
}

/// A numerical decision with the left branch for values at or below the threshold.
#[derive(Debug, PartialEq)]
pub struct Split {
    /// Zero-based input column.
    pub feature: usize,
    /// Comparison boundary at full model precision.
    pub threshold: f64,
    /// How the split recognizes missing values.
    pub missing: MissingType,
    /// Whether missing values take the left branch.
    pub default_left: bool,
    /// Destination for a true comparison.
    pub left: Child,
    /// Destination for a false comparison.
    pub right: Child,
}

/// Decoded destination within a tree.
#[derive(Debug, PartialEq)]
pub enum Child {
    /// Index into the split array.
    Split(usize),
    /// Index into the leaf array, decoded by complementing a negative child.
    Leaf(usize),
}

/// Missing-value mode encoded in decision bits 2 and 3.
#[derive(Debug, PartialEq)]
pub enum MissingType {
    /// Compare NaN as zero.
    None,
    /// Route near-zero values and NaN in the default direction.
    Zero,
    /// Route only NaN in the default direction.
    NaN,
}

/// A load failure with a diagnostic naming the offending field or feature.
#[derive(Debug)]
pub enum ParseError {
    /// Malformed data or inconsistent tree structure.
    Invalid(String),
    /// An unsupported format, objective or model feature.
    Unsupported(String),
}

impl fmt::Display for ParseError {
    /// Describe the problem in terms of the input model.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "invalid model: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported model: {message}"),
        }
    }
}

impl Error for ParseError {}

impl FromStr for Model {
    type Err = ParseError;

    /// Parse and validate a complete LightGBM text model.
    ///
    /// # Errors
    ///
    /// Reject unsupported features and malformed arrays, indices or topology
    /// before returning any trees.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        crate::parser::parse_model(text)
    }
}
