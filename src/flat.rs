use crate::{
    Child, Error, MissingType, Model, Naive, Objective, ParseError, Predictor, Split, Tree,
    ZERO_THRESHOLD as K_ZERO_THRESHOLD,
};
use std::collections::VecDeque;
use std::str::FromStr;

/// High bit of `Node::children`: set on leaf nodes (lower 31 bits hold own node index in `nodes`).
const LEAF_BIT: u32 = 1 << 31;

/// Mask extracting the 31-bit node index in `Flat::nodes` from `Node::children`.
const INDEX_MASK: u32 = LEAF_BIT - 1;

/// Maximum number of `Node` slots addressable with 31-bit indices.
const MAX_NODES: usize = LEAF_BIT as usize;

/// Number of top tree levels laid out ensemble-wide in breadth-first order so hot upper nodes
/// stay densely packed across predictions while deeper subtrees remain contiguous per tree.
const TOP_BFS_DEPTH: usize = 3;

/// Number of independent trees advanced together in the main interleaved group.
const GROUP_SIZE: usize = 16;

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
    /// For internal nodes: index of the left child in `Flat::nodes` (right child is at `+ 1`,
    /// aligned on a 32-byte boundary so siblings stay within one 64-byte cache line).
    /// For leaf nodes: own index in `Flat::nodes` with `LEAF_BIT` set, forming a self-loop.
    children: u32,
    /// Packed `(feature_idx << 4) | mode` for internal nodes; `0` for leaves.
    meta: u32,
}

impl Node {
    const EMPTY: Self = Self::leaf_at(0.0, 0);

    #[inline]
    const fn leaf_at(value: f64, node_idx: u32) -> Self {
        Self {
            value,
            children: node_idx | LEAF_BIT,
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

    #[inline]
    const fn is_internal(self) -> bool {
        (self.children as i32) >= 0
    }
}

const _: () = {
    assert!(std::mem::size_of::<Node>() == 16);
    assert!(std::mem::align_of::<Node>() == 16);
};

/// A cache-friendly numerical ensemble with compact 16-byte nodes and 32-byte aligned sibling pairs.
///
/// Load a LightGBM text model using [`FromStr`] (`Flat::from_str` or `text.parse::<Flat>()`).
/// At load time the top levels of all trees are laid out together in breadth-first order
/// across the ensemble, and deeper subtrees follow in per-tree breadth-first order. Prediction
/// advances groups of independent trees together and sums leaf values in tree order, so
/// [`Predictor::predict_raw`] and [`Predictor::predict`] perform no heap allocations.
///
/// Ensembles too large for the compact 31-bit node indices are still accepted: they are
/// scored by the [`Naive`] traversal instead, with identical results and error contracts.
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
    nodes: Box<[Node]>,
    num_features: usize,
    objective: Objective,
    has_zero_check: bool,
    /// Scalar engine used when the ensemble exceeds the flat node capacity.
    /// When set, `roots` and `nodes` are empty.
    fallback: Option<Naive>,
}

impl Flat {
    /// Build a predictor that delegates to [`Naive`] for an ensemble the flat layout cannot index.
    fn with_naive_fallback(text: &str, model: Model) -> Result<Self, Error> {
        let num_features = model.feature_names.len();
        let objective = model.objective;
        // Release the parsed trees before `Naive` parses its own copy.
        drop(model.trees);
        let naive = Naive::from_str(text)?;
        Ok(Self {
            roots: Box::default(),
            nodes: Box::default(),
            num_features,
            objective,
            has_zero_check: false,
            fallback: Some(naive),
        })
    }

    /// Compile a validated in-memory LightGBM [`Model`] into the compact flat layout.
    /// The caller has already checked the feature width with `validate_feature_index`.
    fn from_model(model: Model) -> Result<Self, Error> {
        let num_trees = model.trees.len();
        let alloc_len = required_nodes(&model).ok_or_else(|| {
            ParseError::Unsupported("model exceeds maximum flat node capacity".into())
        })?;

        let mut roots = Vec::with_capacity(num_trees);
        let mut nodes: Box<[Node]> = vec![Node::EMPTY; alloc_len].into_boxed_slice();
        // Start sibling pairs on a 32-byte aligned address so `[left, right]` never splits
        // across a 64-byte cache line. `nodes` is already a boxed slice, so its address is fixed.
        let mut cursor = if alloc_len == 0 {
            0
        } else {
            usize::from((nodes.as_ptr() as usize) & 16 != 0)
        };

        let mut tree_flags = vec![0_u32; num_trees];
        let mut frontier = Vec::with_capacity(num_trees);
        let mut next_frontier = Vec::new();
        let mut pending_const_slot: Option<usize> = None;

        // Phase 1: allocate depth-1 pairs for all splitting trees together so hot level-1
        // pairs are contiguous in tree order, and pack constant roots into self-looping slots.
        for (tree_idx, tree) in model.trees.iter().enumerate() {
            if let Some(first) = tree.splits.first() {
                let root_pair = alloc_pair(&mut cursor);
                let root = split_node(first, root_pair as u32);
                tree_flags[tree_idx] |= root.meta;
                roots.push(root);
                frontier.push((tree_idx, 0_usize, root_pair));
            } else {
                let value = tree.leaf_values[0];
                let node_idx =
                    alloc_const_leaf(&mut nodes, &mut cursor, &mut pending_const_slot, value);
                roots.push(Node::leaf_at(value, node_idx));
            }
        }

        // Phase 2: ensemble-wide BFS for the top levels so upper nodes across adjacent
        // tree groups stay densely packed in cache.
        for _ in 1..TOP_BFS_DEPTH {
            if frontier.is_empty() {
                break;
            }
            next_frontier.clear();
            for &(tree_idx, split_idx, pair_base) in &frontier {
                let tree = &model.trees[tree_idx];
                expand_pair(
                    tree,
                    split_idx,
                    pair_base,
                    &mut nodes,
                    &mut cursor,
                    &mut tree_flags[tree_idx],
                    |child_split, child_base| {
                        next_frontier.push((tree_idx, child_split, child_base))
                    },
                );
            }
            std::mem::swap(&mut frontier, &mut next_frontier);
        }

        // Phase 3: finish remaining deeper subtrees in per-tree BFS order.
        // `frontier` preserves ascending `tree_idx` order from phases 1 and 2.
        let mut queue = VecDeque::new();
        let mut idx = 0;
        while idx < frontier.len() {
            let tree_idx = frontier[idx].0;
            let tree = &model.trees[tree_idx];
            while idx < frontier.len() && frontier[idx].0 == tree_idx {
                queue.push_back((frontier[idx].1, frontier[idx].2));
                idx += 1;
            }
            while let Some((split_idx, pair_base)) = queue.pop_front() {
                expand_pair(
                    tree,
                    split_idx,
                    pair_base,
                    &mut nodes,
                    &mut cursor,
                    &mut tree_flags[tree_idx],
                    |child_split, child_base| queue.push_back((child_split, child_base)),
                );
            }
        }

        // Phase 4: record per-tree and ensemble-wide zero-check flags on roots.
        let mut has_zero_check = false;
        for (root, flags) in roots.iter_mut().zip(tree_flags) {
            if flags & MODE_ZERO_CHECK_BIT != 0 {
                root.meta |= MODE_TREE_ZERO_CHECK_BIT;
                has_zero_check = true;
            }
        }

        Ok(Self {
            roots: roots.into_boxed_slice(),
            nodes,
            num_features: model.feature_names.len(),
            objective: model.objective,
            has_zero_check,
            fallback: None,
        })
    }

    /// Score a width-checked row by advancing independent trees together.
    /// Preserve leaf values on early exits and sum in file order, including the tail.
    /// With `CHECK_ZERO` false, no split in the ensemble needs a near-zero check.
    #[inline(never)]
    fn predict_interleaved<const CHECK_ZERO: bool>(&self, row: &[f64]) -> f64 {
        if row.len() <= 32 {
            let mut buf = [0.0_f64; 32];
            return self.dispatch_buffered::<CHECK_ZERO, 32>(&mut buf, row);
        }
        if row.len() <= 256 && self.roots.len() >= 32 {
            let mut buf = [0.0_f64; 256];
            return self.dispatch_buffered::<CHECK_ZERO, 256>(&mut buf, row);
        }
        if row.len() <= 1024 {
            if CHECK_ZERO {
                let (has_nan, has_zero) = scan_row_nan_and_zero(row);
                return match (has_nan, has_zero) {
                    (false, false) => self.eval_interleaved::<false, false, _>(row),
                    (true, false) => self.eval_interleaved::<true, false, _>(row),
                    (false, true) => self.eval_interleaved::<false, true, _>(row),
                    (true, true) => self.eval_interleaved::<true, true, _>(row),
                };
            }
            if !scan_row_nan(row) {
                return self.eval_interleaved::<false, false, _>(row);
            }
        }
        self.eval_interleaved::<true, CHECK_ZERO, _>(row)
    }

    #[inline(always)]
    fn dispatch_buffered<const CHECK_ZERO: bool, const N: usize>(
        &self,
        buf: &mut [f64; N],
        row: &[f64],
    ) -> f64 {
        let mut has_nan = false;
        let mut has_zero = false;
        for (dst, &x) in buf.iter_mut().zip(row) {
            *dst = x;
            has_nan |= x.is_nan();
            if CHECK_ZERO {
                has_zero |= x.abs() <= K_ZERO_THRESHOLD;
            }
        }
        let small = SmallRow(buf);
        match (has_nan, CHECK_ZERO && has_zero) {
            (false, false) => self.eval_interleaved::<false, false, _>(small),
            (true, false) => self.eval_interleaved::<true, false, _>(small),
            (false, true) => self.eval_interleaved::<false, true, _>(small),
            (true, true) => self.eval_interleaved::<true, true, _>(small),
        }
    }

    #[inline(never)]
    fn eval_interleaved<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
        &self,
        row: R,
    ) -> f64 {
        let nodes = &self.nodes;
        let mut sum = 0.0;
        let mut rem: &[Node] = &self.roots;

        while let Some((group, rest)) = rem.split_first_chunk::<GROUP_SIZE>() {
            let group_zero = CHECK_ZERO
                && ((group[0].meta
                    | group[1].meta
                    | group[2].meta
                    | group[3].meta
                    | group[4].meta
                    | group[5].meta
                    | group[6].meta
                    | group[7].meta
                    | group[8].meta
                    | group[9].meta
                    | group[10].meta
                    | group[11].meta
                    | group[12].meta
                    | group[13].meta
                    | group[14].meta
                    | group[15].meta)
                    & MODE_TREE_ZERO_CHECK_BIT
                    != 0);
            sum = if group_zero {
                eval_group_16::<CHECK_NAN, true, R>(group, row, nodes, sum)
            } else {
                eval_group_16::<CHECK_NAN, false, R>(group, row, nodes, sum)
            };
            rem = rest;
        }

        if let Some((oct, rest)) = rem.split_first_chunk::<8>() {
            let group_zero = CHECK_ZERO
                && ((oct[0].meta
                    | oct[1].meta
                    | oct[2].meta
                    | oct[3].meta
                    | oct[4].meta
                    | oct[5].meta
                    | oct[6].meta
                    | oct[7].meta)
                    & MODE_TREE_ZERO_CHECK_BIT
                    != 0);
            sum = if group_zero {
                eval_group_8::<CHECK_NAN, true, R>(oct, row, nodes, sum)
            } else {
                eval_group_8::<CHECK_NAN, false, R>(oct, row, nodes, sum)
            };
            rem = rest;
        }

        if let Some((quad, rest)) = rem.split_first_chunk::<4>() {
            let group_zero = CHECK_ZERO
                && ((quad[0].meta | quad[1].meta | quad[2].meta | quad[3].meta)
                    & MODE_TREE_ZERO_CHECK_BIT
                    != 0);
            sum = if group_zero {
                eval_group_4::<CHECK_NAN, true, R>(quad, row, nodes, sum)
            } else {
                eval_group_4::<CHECK_NAN, false, R>(quad, row, nodes, sum)
            };
            rem = rest;
        }

        for &root in rem {
            sum += if CHECK_ZERO && root.meta & MODE_TREE_ZERO_CHECK_BIT != 0 {
                traverse_node::<CHECK_NAN, true, R>(root, row, nodes)
            } else {
                traverse_node::<CHECK_NAN, false, R>(root, row, nodes)
            };
        }

        sum
    }

    // Dispatch once per tree so the common path omits the near-zero check.
    #[inline]
    fn traverse<const CHECK_ZERO: bool>(&self, node: Node, row: &[f64]) -> f64 {
        traverse_node::<true, CHECK_ZERO, _>(node, row, &self.nodes)
    }
}

trait RowLookup: Copy {
    fn get(self, feature_idx: usize) -> f64;
}

impl RowLookup for &[f64] {
    #[inline(always)]
    fn get(self, feature_idx: usize) -> f64 {
        self[feature_idx]
    }
}

#[derive(Clone, Copy)]
struct SmallRow<'a, const N: usize>(&'a [f64; N]);

impl<const N: usize> RowLookup for SmallRow<'_, N> {
    #[inline(always)]
    fn get(self, feature_idx: usize) -> f64 {
        // `N` is a power of two >= `num_features`, and all validated split indices are
        // `< num_features <= N`, so masking by `N - 1` is an identity without bounds checks.
        self.0[feature_idx & (N - 1)]
    }
}

impl FromStr for Flat {
    type Err = Error;

    /// Parse a LightGBM text model and compile its trees into the flat layout.
    /// Rejects malformed or unsupported models at load time.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let model = Model::from_str(text)?;
        validate_feature_index(model.feature_names.len() - 1)?;
        let total_splits: usize = model.trees.iter().map(|t| t.splits.len()).sum();
        validate_split_count(total_splits)?;
        if required_nodes(&model).is_none() {
            return Self::with_naive_fallback(text, model);
        }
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
        if let Some(naive) = &self.fallback {
            return naive.predict_raw(row);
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

#[inline]
fn scan_row_nan(row: &[f64]) -> bool {
    let mut has_nan = false;
    for &x in row {
        has_nan |= x.is_nan();
    }
    has_nan
}

#[inline]
fn scan_row_nan_and_zero(row: &[f64]) -> (bool, bool) {
    let mut has_nan = false;
    let mut has_zero = false;
    for &x in row {
        has_nan |= x.is_nan();
        has_zero |= x.abs() <= K_ZERO_THRESHOLD;
    }
    (has_nan, has_zero)
}

#[inline(always)]
fn decide<const CHECK_NAN: bool, const CHECK_ZERO: bool>(node: Node, x: f64) -> bool {
    // Thresholds are validated as non-NaN at parse time, so `!(x <= thr)` equals
    // `x > thr || x.is_nan()` using a single floating-point comparison.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let normal_right = if CHECK_NAN && node.meta & MODE_NAN_RIGHT_BIT != 0 {
        !(x <= node.value)
    } else {
        x > node.value
    };
    if CHECK_ZERO {
        let use_zero = (node.meta & MODE_ZERO_CHECK_BIT != 0) & (x.abs() <= K_ZERO_THRESHOLD);
        let zero_right = node.meta & MODE_ZERO_RIGHT_BIT != 0;
        if use_zero { zero_right } else { normal_right }
    } else {
        normal_right
    }
}

#[inline(always)]
fn step_root<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    node: Node,
    row: R,
) -> u32 {
    let x = row.get(node.feature_idx());
    let right = decide::<CHECK_NAN, CHECK_ZERO>(node, x);
    let step = u32::from(right) & ((!node.children) >> 31);
    node.children + step
}

#[inline(always)]
fn step_idx<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    idx: u32,
    row: R,
    nodes: &[Node],
) -> u32 {
    let node = nodes[(idx & INDEX_MASK) as usize];
    let x = row.get(node.feature_idx());
    let right = decide::<CHECK_NAN, CHECK_ZERO>(node, x);
    let step = u32::from(right) & ((!node.children) >> 31);
    node.children + step
}

#[inline]
fn traverse_node<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    mut node: Node,
    row: R,
    nodes: &[Node],
) -> f64 {
    while node.is_internal() {
        let x = row.get(node.feature_idx());
        let right = decide::<CHECK_NAN, CHECK_ZERO>(node, x);
        node = nodes[node.children as usize + usize::from(right)];
    }
    node.value
}

#[inline]
fn finish_idx<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    idx: u32,
    row: R,
    nodes: &[Node],
) -> f64 {
    traverse_node::<CHECK_NAN, CHECK_ZERO, R>(nodes[(idx & INDEX_MASK) as usize], row, nodes)
}

#[inline(always)]
fn eval_group_16<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    roots: &[Node; 16],
    row: R,
    nodes: &[Node],
    mut sum: f64,
) -> f64 {
    let mut i0 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[0], row);
    let mut i1 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[1], row);
    let mut i2 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[2], row);
    let mut i3 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[3], row);
    let mut i4 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[4], row);
    let mut i5 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[5], row);
    let mut i6 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[6], row);
    let mut i7 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[7], row);
    let mut i8 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[8], row);
    let mut i9 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[9], row);
    let mut i10 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[10], row);
    let mut i11 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[11], row);
    let mut i12 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[12], row);
    let mut i13 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[13], row);
    let mut i14 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[14], row);
    let mut i15 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[15], row);

    loop {
        let leaves = (i0 >> 31)
            + (i1 >> 31)
            + (i2 >> 31)
            + (i3 >> 31)
            + (i4 >> 31)
            + (i5 >> 31)
            + (i6 >> 31)
            + (i7 >> 31)
            + (i8 >> 31)
            + (i9 >> 31)
            + (i10 >> 31)
            + (i11 >> 31)
            + (i12 >> 31)
            + (i13 >> 31)
            + (i14 >> 31)
            + (i15 >> 31);
        if leaves >= 14 {
            if leaves == 16 {
                sum += nodes[(i0 & INDEX_MASK) as usize].value;
                sum += nodes[(i1 & INDEX_MASK) as usize].value;
                sum += nodes[(i2 & INDEX_MASK) as usize].value;
                sum += nodes[(i3 & INDEX_MASK) as usize].value;
                sum += nodes[(i4 & INDEX_MASK) as usize].value;
                sum += nodes[(i5 & INDEX_MASK) as usize].value;
                sum += nodes[(i6 & INDEX_MASK) as usize].value;
                sum += nodes[(i7 & INDEX_MASK) as usize].value;
                sum += nodes[(i8 & INDEX_MASK) as usize].value;
                sum += nodes[(i9 & INDEX_MASK) as usize].value;
                sum += nodes[(i10 & INDEX_MASK) as usize].value;
                sum += nodes[(i11 & INDEX_MASK) as usize].value;
                sum += nodes[(i12 & INDEX_MASK) as usize].value;
                sum += nodes[(i13 & INDEX_MASK) as usize].value;
                sum += nodes[(i14 & INDEX_MASK) as usize].value;
                sum += nodes[(i15 & INDEX_MASK) as usize].value;
                return sum;
            }
            break;
        }
        i0 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
        i1 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
        i2 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
        i3 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
        i4 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i4, row, nodes);
        i5 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i5, row, nodes);
        i6 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i6, row, nodes);
        i7 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i7, row, nodes);
        i8 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i8, row, nodes);
        i9 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i9, row, nodes);
        i10 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i10, row, nodes);
        i11 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i11, row, nodes);
        i12 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i12, row, nodes);
        i13 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i13, row, nodes);
        i14 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i14, row, nodes);
        i15 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i15, row, nodes);
    }

    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i4, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i5, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i6, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i7, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i8, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i9, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i10, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i11, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i12, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i13, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i14, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i15, row, nodes);
    sum
}

#[inline(always)]
fn eval_group_8<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    roots: &[Node; 8],
    row: R,
    nodes: &[Node],
    mut sum: f64,
) -> f64 {
    let mut i0 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[0], row);
    let mut i1 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[1], row);
    let mut i2 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[2], row);
    let mut i3 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[3], row);
    let mut i4 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[4], row);
    let mut i5 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[5], row);
    let mut i6 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[6], row);
    let mut i7 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[7], row);

    loop {
        let leaves = (i0 >> 31)
            + (i1 >> 31)
            + (i2 >> 31)
            + (i3 >> 31)
            + (i4 >> 31)
            + (i5 >> 31)
            + (i6 >> 31)
            + (i7 >> 31);
        if leaves >= 7 {
            if leaves == 8 {
                sum += nodes[(i0 & INDEX_MASK) as usize].value;
                sum += nodes[(i1 & INDEX_MASK) as usize].value;
                sum += nodes[(i2 & INDEX_MASK) as usize].value;
                sum += nodes[(i3 & INDEX_MASK) as usize].value;
                sum += nodes[(i4 & INDEX_MASK) as usize].value;
                sum += nodes[(i5 & INDEX_MASK) as usize].value;
                sum += nodes[(i6 & INDEX_MASK) as usize].value;
                sum += nodes[(i7 & INDEX_MASK) as usize].value;
                return sum;
            }
            break;
        }
        i0 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
        i1 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
        i2 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
        i3 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
        i4 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i4, row, nodes);
        i5 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i5, row, nodes);
        i6 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i6, row, nodes);
        i7 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i7, row, nodes);
    }

    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i4, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i5, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i6, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i7, row, nodes);
    sum
}

#[inline(always)]
fn eval_group_4<const CHECK_NAN: bool, const CHECK_ZERO: bool, R: RowLookup>(
    roots: &[Node; 4],
    row: R,
    nodes: &[Node],
    mut sum: f64,
) -> f64 {
    let mut i0 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[0], row);
    let mut i1 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[1], row);
    let mut i2 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[2], row);
    let mut i3 = step_root::<CHECK_NAN, CHECK_ZERO, R>(roots[3], row);

    loop {
        let leaves = (i0 >> 31) + (i1 >> 31) + (i2 >> 31) + (i3 >> 31);
        if leaves >= 3 {
            if leaves == 4 {
                sum += nodes[(i0 & INDEX_MASK) as usize].value;
                sum += nodes[(i1 & INDEX_MASK) as usize].value;
                sum += nodes[(i2 & INDEX_MASK) as usize].value;
                sum += nodes[(i3 & INDEX_MASK) as usize].value;
                return sum;
            }
            break;
        }
        i0 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
        i1 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
        i2 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
        i3 = step_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
    }

    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i0, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i1, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i2, row, nodes);
    sum += finish_idx::<CHECK_NAN, CHECK_ZERO, R>(i3, row, nodes);
    sum
}

fn expand_pair(
    tree: &Tree,
    split_idx: usize,
    pair_base: usize,
    nodes: &mut [Node],
    cursor: &mut usize,
    flags: &mut u32,
    mut push_child: impl FnMut(usize, usize),
) {
    let split = &tree.splits[split_idx];
    for (side, child) in [&split.left, &split.right].into_iter().enumerate() {
        let slot = pair_base + side;
        nodes[slot] = match *child {
            Child::Leaf(i) => Node::leaf_at(tree.leaf_values[i], slot as u32),
            Child::Split(i) => {
                let child_base = alloc_pair(cursor);
                push_child(i, child_base);
                let node = split_node(&tree.splits[i], child_base as u32);
                *flags |= node.meta;
                node
            }
        };
    }
}

fn alloc_const_leaf(
    nodes: &mut [Node],
    cursor: &mut usize,
    pending_slot: &mut Option<usize>,
    value: f64,
) -> u32 {
    if let Some(slot) = pending_slot.take() {
        nodes[slot] = Node::leaf_at(value, slot as u32);
        return slot as u32;
    }
    let pair_base = alloc_pair(cursor);
    nodes[pair_base] = Node::leaf_at(value, pair_base as u32);
    *pending_slot = Some(pair_base + 1);
    pair_base as u32
}

/// Number of `Node` slots the flat layout needs for `model`, or `None` when the ensemble
/// cannot be addressed with 31-bit node indices.
fn required_nodes(model: &Model) -> Option<usize> {
    let total_splits: usize = model.trees.iter().map(|t| t.splits.len()).sum();
    let const_trees = model.trees.iter().filter(|t| t.splits.is_empty()).count();
    node_slots(total_splits, const_trees)
}

/// Slot count for `total_splits` sibling pairs plus packed constant roots and one alignment
/// slot, or `None` when it exceeds `MAX_NODES` or overflows.
fn node_slots(total_splits: usize, const_trees: usize) -> Option<usize> {
    let total_pairs = total_splits.checked_add(const_trees.div_ceil(2))?;
    if total_pairs == 0 {
        return Some(0);
    }
    total_pairs
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .filter(|&n| n <= MAX_NODES)
}

/// Preserve the historical load-time limit: ensembles with more than `u32::MAX` total splits
/// are rejected rather than delegated to the [`Naive`] fallback.
fn validate_split_count(total_splits: usize) -> Result<(), Error> {
    if u64::try_from(total_splits).map_or(true, |n| n > u64::from(u32::MAX)) {
        return Err(
            ParseError::Unsupported("model exceeds maximum flat node capacity".into()).into(),
        );
    }
    Ok(())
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

#[inline]
fn alloc_pair(cursor: &mut usize) -> usize {
    let base = *cursor;
    *cursor = base + 2;
    base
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
    fn node_capacity_boundary_is_exact() {
        assert_eq!(node_slots(0, 0), Some(0));
        assert_eq!(node_slots(1, 1), Some(5));
        // 2 * pairs + 1 alignment slot must fit within `MAX_NODES`.
        let max_pairs = (MAX_NODES - 1) / 2;
        assert_eq!(node_slots(max_pairs, 0), Some(2 * max_pairs + 1));
        assert_eq!(node_slots(max_pairs - 1, 2), Some(2 * max_pairs + 1));
        assert_eq!(node_slots(max_pairs + 1, 0), None);
        assert_eq!(node_slots(1 << 30, 0), None);
        assert_eq!(node_slots(usize::MAX, 2), None);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn split_count_limit_matches_historical_contract() {
        let limit = u32::MAX as usize;
        assert!(validate_split_count(0).is_ok());
        assert!(validate_split_count(limit).is_ok());
        // The fallback range starts well below the historical limit.
        assert!(node_slots(limit, 0).is_none());
        for over in [limit + 1, usize::MAX] {
            assert!(matches!(
                validate_split_count(over),
                Err(Error::Model(ParseError::Unsupported(reason)))
                    if reason == "model exceeds maximum flat node capacity"
            ));
        }
    }

    #[test]
    fn naive_fallback_matches_flat_and_keeps_error_contracts() {
        let text = sample_model(
            "binary sigmoid:1",
            concat!(
                "Tree=0\nnum_leaves=3\nsplit_feature=0 1\nthreshold=0.5 0\ndecision_type=2 4\nleft_child=-1 -2\nright_child=1 -3\nleaf_value=10 -1 3\n\n",
                "Tree=1\nnum_leaves=1\nleaf_value=0.25\n\n",
                "Tree=2\nnum_leaves=2\nsplit_feature=1\nthreshold=-0.5\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=-2 2"
            ),
        );
        let model = Model::from_str(&text).unwrap();
        let fallback = Flat::with_naive_fallback(&text, model).unwrap();
        assert!(fallback.roots.is_empty() && fallback.nodes.is_empty());
        let flat = Flat::from_str(&text).unwrap();
        assert!(flat.fallback.is_none());
        let naive = Naive::from_str(&text).unwrap();

        let edge = K_ZERO_THRESHOLD;
        let rows = [
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, edge],
            [f64::NAN, f64::NAN],
            [f64::INFINITY, f64::NEG_INFINITY],
            [0.5, -0.5],
        ];
        for row in rows {
            let expected = naive.predict_raw(&row).unwrap().to_bits();
            assert_eq!(fallback.predict_raw(&row).unwrap().to_bits(), expected);
            assert_eq!(flat.predict_raw(&row).unwrap().to_bits(), expected);
            assert_eq!(
                fallback.predict(&row).unwrap().to_bits(),
                naive.predict(&row).unwrap().to_bits()
            );
        }
        assert!(matches!(
            fallback.predict_raw(&[0.0]),
            Err(Error::RowWidthMismatch {
                expected: 2,
                actual: 1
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
