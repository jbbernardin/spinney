use crate::{
    Child, Error, MissingType, Model, Objective, ParseError, Predictor, Split, Tree,
    ZERO_THRESHOLD as K_ZERO_THRESHOLD,
};
use std::collections::VecDeque;
use std::str::FromStr;

/// Sentinel `Node::children` value marking a leaf node.
const LEAF: u32 = u32::MAX;

/// Bit 0 of `Node::meta`: when set, `NaN` follows the right child.
const MODE_NAN_RIGHT_BIT: u32 = 1 << 0;

/// Bit 1 of `Node::meta`: when set, inputs with `|x| <= kZeroThreshold` use `MODE_ZERO_RIGHT_BIT`.
const MODE_ZERO_CHECK_BIT: u32 = 1 << 1;

/// Bit 2 of `Node::meta`: direction for near-zero inputs when `MODE_ZERO_CHECK_BIT` is set.
const MODE_ZERO_RIGHT_BIT: u32 = 1 << 2;

/// Bit 3 of `Node::meta` (root nodes only): set when any split in the tree needs a near-zero check.
const MODE_TREE_ZERO_CHECK_BIT: u32 = 1 << 3;

/// Number of low bits reserved for split decision mode flags in `Node::meta`.
const MODE_BITS: u32 = 4;

/// Maximum feature index representable in the upper 28 bits of `Node::meta`.
const MAX_FEATURE_IDX: usize = (1 << (32 - MODE_BITS)) - 1;

/// A 16-byte node storing either an internal split or a leaf value.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy)]
struct Node {
    /// Split threshold for internal nodes, or leaf value for leaf nodes.
    value: f64,
    /// Index of the child `Pair` in `Flat::pairs`, or `LEAF` for leaf nodes.
    children: u32,
    /// Packed `(feature_idx << 4) | mode` for internal nodes; unused for leaves.
    meta: u32,
}

impl Node {
    #[inline]
    const fn leaf(value: f64) -> Self {
        Self {
            value,
            children: LEAF,
            meta: 0,
        }
    }

    #[inline]
    const fn internal(threshold: f64, children: u32, feature_idx: u32, mode: u32) -> Self {
        Self {
            value: threshold,
            children,
            meta: (feature_idx << MODE_BITS) | mode,
        }
    }

    #[inline]
    const fn feature_idx(self) -> usize {
        (self.meta >> MODE_BITS) as usize
    }
}

/// An adjacent `[left, right]` sibling pair aligned to stay within one 64-byte cache line.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy)]
struct Pair([Node; 2]);

impl Pair {
    const EMPTY: Self = Self([Node::leaf(0.0), Node::leaf(0.0)]);
}

const _: () = {
    assert!(std::mem::size_of::<Node>() == 16);
    assert!(std::mem::align_of::<Node>() == 16);
    assert!(std::mem::size_of::<Pair>() == 32);
    assert!(std::mem::align_of::<Pair>() == 32);
};

/// A cache-friendly numerical ensemble with compact 16-byte nodes and 32-byte aligned sibling pairs.
///
/// Load a LightGBM text model using [`FromStr`] (`Flat::from_str` or `text.parse::<Flat>()`).
/// Trees are flattened in breadth-first order at load time so [`Predictor::predict_raw`] and
/// [`Predictor::predict`] perform no heap allocations.
///
/// # Example
///
/// ```
/// use spinney::{Flat, Predictor};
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
/// let predictor = Flat::from_str(model_text)?;
/// assert_eq!(predictor.predict_raw(&[1.0, 0.0])?, -1.0);
/// assert_eq!(predictor.predict(&[2.0, 0.0])?, 2.5);
/// # Ok::<(), spinney::Error>(())
/// ```
#[derive(Debug)]
pub struct Flat {
    roots: Box<[Node]>,
    pairs: Box<[Pair]>,
    num_features: usize,
    objective: Objective,
    has_zero_check: bool,
}

impl Flat {
    /// Compile a validated in-memory LightGBM [`Model`] into the compact flat layout.
    fn from_model(model: Model) -> Result<Self, Error> {
        validate_feature_index(model.feature_names.len() - 1)?;

        let total_splits: usize = model.trees.iter().map(|t| t.splits.len()).sum();
        let mut roots = Vec::with_capacity(model.trees.len());
        let mut pairs = Vec::with_capacity(total_splits);
        let mut queue = VecDeque::new();
        let mut has_zero_check = false;

        for tree in &model.trees {
            let (root, tree_uses_zero_check) = flatten_tree(tree, &mut pairs, &mut queue)?;
            roots.push(root);
            has_zero_check |= tree_uses_zero_check;
        }

        Ok(Self {
            roots: roots.into_boxed_slice(),
            pairs: pairs.into_boxed_slice(),
            num_features: model.feature_names.len(),
            objective: model.objective,
            has_zero_check,
        })
    }

    /// Score a width-checked row by advancing independent trees together.
    /// Preserve leaf values on early exits and sum in file order, including the tail.
    /// With `CHECK_ZERO` false, no split in the ensemble needs a near-zero check.
    fn predict_interleaved<const CHECK_ZERO: bool>(&self, _row: &[f64]) -> f64 {
        unimplemented!("interleaved Flat traversal")
    }

    // Dispatch once per tree so the common path omits the near-zero check.
    #[inline]
    fn traverse<const CHECK_ZERO: bool>(&self, mut node: Node, row: &[f64]) -> f64 {
        while node.children != LEAF {
            let x = row[node.feature_idx()];
            let right = if CHECK_ZERO
                && node.meta & MODE_ZERO_CHECK_BIT != 0
                && x.abs() <= K_ZERO_THRESHOLD
            {
                node.meta & MODE_ZERO_RIGHT_BIT != 0
            } else {
                x > node.value || (node.meta & MODE_NAN_RIGHT_BIT != 0 && x.is_nan())
            };
            node = self.pairs[node.children as usize].0[usize::from(right)];
        }
        node.value
    }
}

impl FromStr for Flat {
    type Err = Error;

    /// Parse a LightGBM text model and compile its trees into the flat layout.
    /// Rejects malformed or unsupported models at load time.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let model = Model::from_str(text)?;
        Self::from_model(model)
    }
}

impl Predictor for Flat {
    /// Accumulate the selected leaf values in tree order using `f64` arithmetic.
    ///
    /// Requires exactly one value per model feature.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        if row.len() != self.num_features {
            return Err(Error::row_width(self.num_features, row.len()));
        }
        if self.roots.len() >= 8 {
            return Ok(if self.has_zero_check {
                self.predict_interleaved::<true>(row)
            } else {
                self.predict_interleaved::<false>(row)
            });
        }
        let mut sum = 0.0;
        for &root in &self.roots {
            sum += if self.has_zero_check && root.meta & MODE_TREE_ZERO_CHECK_BIT != 0 {
                self.traverse::<true>(root, row)
            } else {
                self.traverse::<false>(root, row)
            };
        }
        Ok(sum)
    }

    /// Apply the model's objective to the accumulated raw score.
    ///
    /// Requires exactly one value per model feature.
    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        let raw = self.predict_raw(row)?;
        Ok(self.objective.apply(raw))
    }
}

fn flatten_tree(
    tree: &Tree,
    pairs: &mut Vec<Pair>,
    queue: &mut VecDeque<(usize, usize)>,
) -> Result<(Node, bool), Error> {
    let Some(first) = tree.splits.first() else {
        return Ok((Node::leaf(tree.leaf_values[0]), false));
    };

    let root_pair = alloc_pair(pairs)?;
    let mut root = split_node(first, root_pair);
    let mut flags = root.meta;
    queue.push_back((0, root_pair as usize));

    while let Some((split_idx, pair_idx)) = queue.pop_front() {
        let split = &tree.splits[split_idx];
        for (side, child) in [&split.left, &split.right].into_iter().enumerate() {
            pairs[pair_idx].0[side] = match *child {
                Child::Leaf(i) => Node::leaf(tree.leaf_values[i]),
                Child::Split(i) => {
                    let pair = alloc_pair(pairs)?;
                    queue.push_back((i, pair as usize));
                    let node = split_node(&tree.splits[i], pair);
                    flags |= node.meta;
                    node
                }
            };
        }
    }

    let needs_zero_check = flags & MODE_ZERO_CHECK_BIT != 0;
    if needs_zero_check {
        root.meta |= MODE_TREE_ZERO_CHECK_BIT;
    }
    Ok((root, needs_zero_check))
}

fn validate_feature_index(max_feature_idx: usize) -> Result<(), Error> {
    if max_feature_idx > MAX_FEATURE_IDX {
        return Err(ParseError::Unsupported(format!(
            "max_feature_idx={max_feature_idx} exceeds flat engine limit {MAX_FEATURE_IDX}"
        ))
        .into());
    }
    Ok(())
}

fn alloc_pair(pairs: &mut Vec<Pair>) -> Result<u32, Error> {
    let idx = pairs.len();
    let idx_u32 = u32::try_from(idx)
        .ok()
        .filter(|&v| v != LEAF)
        .ok_or_else(|| {
            ParseError::Unsupported("model exceeds maximum flat node capacity".into())
        })?;
    pairs.push(Pair::EMPTY);
    Ok(idx_u32)
}

/// Encode LightGBM's dense-row numerical decision behavior into 3 mode bits.
///
/// LightGBM's dense prediction path (`RowPairFunctionFromDenseMatrix` in `src/c_api.cpp`)
/// keeps an input entry only when `fabs(x) > kZeroThreshold || isnan(x)` and reads dropped
/// entries back as `0.0` before calling `Tree::NumericalDecision`. As a result, any value
/// with `|x| <= kZeroThreshold` is evaluated as `0.0` under every missing type.
fn split_node(decision: &Split, pair: u32) -> Node {
    let threshold = decision.threshold;
    let nan_right = match decision.missing {
        MissingType::None => threshold < 0.0,
        MissingType::Zero | MissingType::NaN => !decision.default_left,
    };

    let zero_right = match decision.missing {
        MissingType::None | MissingType::NaN => threshold < 0.0,
        MissingType::Zero => !decision.default_left,
    };

    // Only keep a runtime near-zero check when the raw comparison `x > threshold` could
    // disagree with `zero_right` for some `x` in `[-kZeroThreshold, kZeroThreshold]`.
    let needs_zero_check = if zero_right {
        threshold >= -K_ZERO_THRESHOLD
    } else {
        threshold < K_ZERO_THRESHOLD
    };

    let mut mode = 0_u32;
    if nan_right {
        mode |= MODE_NAN_RIGHT_BIT;
    }
    if needs_zero_check {
        mode |= MODE_ZERO_CHECK_BIT;
        if zero_right {
            mode |= MODE_ZERO_RIGHT_BIT;
        }
    }
    Node::internal(threshold, pair, decision.feature as u32, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_model(objective: &str, body: &str) -> String {
        let body = body.replace("num_leaves=", "num_cat=0\nnum_leaves=");
        format!(
            "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=1\nobjective={objective}\nfeature_names=x y\n\n{body}\nend of trees\n"
        )
    }

    #[test]
    fn handles_minimal_single_leaf_and_zero_missing_boundary_thresholds() {
        // LightGBM omits split arrays on single-leaf trees.
        let single_leaf = sample_model("regression", "Tree=0\nnum_leaves=1\nleaf_value=3.25");
        let flat = Flat::from_str(&single_leaf).unwrap();
        assert_eq!(
            flat.predict_raw(&[0.0, 0.0]).unwrap().to_bits(),
            3.25_f64.to_bits()
        );

        // Zero-missing right at -kZeroThreshold must keep the zero check active.
        let edge = K_ZERO_THRESHOLD;
        let below_neg_edge = f64::from_bits((-edge).to_bits() + 1);
        let boundary = sample_model(
            "regression",
            &format!(
                "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold={}\ndecision_type=4\nleft_child=-1\nright_child=-2\nleaf_value=-1 1",
                -edge
            ),
        );
        let flat = Flat::from_str(&boundary).unwrap();
        assert!(flat.has_zero_check);
        // -edge is within [-kZeroThreshold, kZeroThreshold], so default_right -> 1.0.
        assert_eq!(flat.predict_raw(&[-edge, 0.0]).unwrap(), 1.0);
        // Slightly below -edge is outside zero band and <= -edge -> left -> -1.0.
        assert_eq!(flat.predict_raw(&[below_neg_edge, 0.0]).unwrap(), -1.0);
        // NaN follows default_right -> 1.0.
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), 1.0);
    }

    #[test]
    fn exercises_both_fast_and_zero_check_traversal_paths() {
        // Fast path (has_zero_check == false): thresholds outside [-kZeroThreshold, kZeroThreshold].
        let fast_model = sample_model(
            "binary sigmoid:1",
            "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold=-0.5\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=-2 2\n\nTree=1\nnum_leaves=2\nsplit_feature=1\nthreshold=0.5\ndecision_type=10\nleft_child=-1\nright_child=-2\nleaf_value=1 -1",
        );
        let fast = Flat::from_str(&fast_model).unwrap();
        assert!(!fast.has_zero_check);
        // NaN on tree 0 (None, thr -0.5): 0.0 > -0.5 -> right (2).
        // NaN on tree 1 (NaN, default_left): left (1). Total = 3.0.
        assert_eq!(fast.predict_raw(&[f64::NAN, f64::NAN]).unwrap(), 3.0);
        let expected_prob = 1.0 / (1.0 + (-3.0_f64).exp());
        assert!((fast.predict(&[f64::NAN, f64::NAN]).unwrap() - expected_prob).abs() <= 1e-12);
    }

    #[test]
    fn matches_lightgbm_dense_near_zero_snapping_across_all_missing_modes() {
        let edge = K_ZERO_THRESHOLD;
        let below_edge = f64::from_bits(edge.to_bits() - 1);
        let above_edge = f64::from_bits(edge.to_bits() + 1);
        let below_neg_edge = f64::from_bits((-edge).to_bits() + 1);

        // Missing::NaN with threshold == -kZeroThreshold and default_left=true (decision_type=10):
        // LightGBM maps x=-edge to 0.0, and 0.0 > -edge goes right (1.0), while NaN goes left (-1.0).
        let nan_neg_edge_left = sample_model(
            "regression",
            &format!(
                "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold={}\ndecision_type=10\nleft_child=-1\nright_child=-2\nleaf_value=-1 1",
                -edge
            ),
        );
        let flat = Flat::from_str(&nan_neg_edge_left).unwrap();
        assert!(flat.has_zero_check);
        assert_eq!(flat.predict_raw(&[-edge, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[0.0, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[below_neg_edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), -1.0);

        // Missing::NaN with threshold == 0.0 and default_left=false (decision_type=8):
        // LightGBM maps x=+edge to 0.0, and 0.0 <= 0.0 goes left (-1.0), while NaN goes right (1.0).
        let nan_zero_right = sample_model(
            "regression",
            "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold=0\ndecision_type=8\nleft_child=-1\nright_child=-2\nleaf_value=-1 1",
        );
        let flat = Flat::from_str(&nan_zero_right).unwrap();
        assert!(flat.has_zero_check);
        assert_eq!(flat.predict_raw(&[edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[-edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[above_edge, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), 1.0);

        // Missing::None with threshold == -0.0: NaN and near-zero both map to 0.0 <= -0.0 (left).
        let none_neg_zero = sample_model(
            "regression",
            "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold=-0.0\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=-1 1",
        );
        let flat = Flat::from_str(&none_neg_zero).unwrap();
        assert!(flat.has_zero_check);
        assert_eq!(flat.predict_raw(&[edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[above_edge, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), -1.0);

        // Missing::Zero with default_left right below +kZeroThreshold stays active.
        let zero_below_edge = sample_model(
            "regression",
            &format!(
                "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold={below_edge}\ndecision_type=6\nleft_child=-1\nright_child=-2\nleaf_value=-1 1"
            ),
        );
        let flat = Flat::from_str(&zero_below_edge).unwrap();
        assert!(flat.has_zero_check);
        assert_eq!(flat.predict_raw(&[edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[above_edge, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), -1.0);

        // At threshold == +kZeroThreshold, Missing::Zero with default_left simplifies out.
        let simplified = sample_model(
            "regression",
            &format!(
                "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold={edge}\ndecision_type=6\nleft_child=-1\nright_child=-2\nleaf_value=-1 1"
            ),
        );
        let flat = Flat::from_str(&simplified).unwrap();
        assert!(!flat.has_zero_check);
        assert_eq!(flat.predict_raw(&[edge, 0.0]).unwrap(), -1.0);
        assert_eq!(flat.predict_raw(&[above_edge, 0.0]).unwrap(), 1.0);
        assert_eq!(flat.predict_raw(&[f64::NAN, 0.0]).unwrap(), -1.0);
    }

    #[test]
    fn packing_boundary_is_checked_without_allocating_millions_of_feature_names() {
        validate_feature_index(MAX_FEATURE_IDX).unwrap();
        let node = Node::internal(0.0, 0, MAX_FEATURE_IDX as u32, MODE_NAN_RIGHT_BIT);
        assert_eq!(node.feature_idx(), MAX_FEATURE_IDX);
        assert!(matches!(
            validate_feature_index(MAX_FEATURE_IDX + 1),
            Err(Error::Model(ParseError::Unsupported(reason))) if reason.contains("flat engine limit")
        ));
    }

    #[test]
    fn rejects_oversized_header_without_feature_names() {
        let too_wide = format!(
            "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx={}\nobjective=regression\nTree=0\nnum_leaves=1\nleaf_value=1\nend of trees\n",
            MAX_FEATURE_IDX + 1
        );
        assert!(Flat::from_str(&too_wide).is_err());
    }

    #[test]
    fn dispatches_zero_check_per_tree_and_checks_exact_row_width() {
        let mixed = sample_model(
            "regression",
            concat!(
                "Tree=0\nnum_leaves=2\nsplit_feature=0\nthreshold=0.5\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=10 20\n\n",
                "Tree=1\nnum_leaves=2\nsplit_feature=1\nthreshold=0\ndecision_type=4\nleft_child=-1\nright_child=-2\nleaf_value=-1 3\n\n",
                "Tree=2\nnum_leaves=1\nleaf_value=0.5"
            ),
        );
        let flat = Flat::from_str(&mixed).unwrap();
        assert!(flat.has_zero_check);
        // Tree 0 needs no zero check, tree 1 needs it, tree 2 is a single leaf.
        assert_eq!(flat.roots[0].meta & MODE_TREE_ZERO_CHECK_BIT, 0);
        assert_ne!(flat.roots[1].meta & MODE_TREE_ZERO_CHECK_BIT, 0);
        assert_eq!(flat.roots[2].meta & MODE_TREE_ZERO_CHECK_BIT, 0);

        // Tree 0: 0.0 <= 0.5 -> 10.0; Tree 1: 0.0 is zero-missing default_right -> 3.0; Tree 2: 0.5.
        assert_eq!(flat.predict_raw(&[0.0, 0.0]).unwrap(), 13.5);
        // Match Naive's exact-width contract, even for unused columns.
        assert!(matches!(
            flat.predict_raw(&[0.0, 0.0, 999.0, f64::NAN]),
            Err(Error::RowWidthMismatch {
                expected: 2,
                actual: 4
            })
        ));
    }

    #[test]
    fn reports_row_width_error_clearly() {
        let text = sample_model("regression", "Tree=0\nnum_leaves=1\nleaf_value=1");
        let flat = Flat::from_str(&text).unwrap();
        let err = flat.predict_raw(&[0.0]).unwrap_err();
        assert!(err.to_string().contains("expected row of width 2"));
    }
}
