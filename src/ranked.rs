//! Exact per-feature ranks and interleaved tree traversal.

use crate::{
    Child, Error, Flat, MissingType, Model, Naive, Objective, Predictor, Tree, ZERO_THRESHOLD,
};
use std::collections::BTreeMap;
use std::str::FromStr;

/// Maximum number of distinct split columns, so a feature id fits in `u8`.
const MAX_FEATURES: usize = 256;

/// Maximum distinct cutpoints per column. Split ranks then span `0..=254`
/// and ordinals span `0..=255`, which leaves `LEAF_RANK` free.
const MAX_CUTPOINTS: usize = 255;

/// Rank marking a leaf. No ordinal exceeds it, so a leaf always takes `left`.
const LEAF_RANK: u8 = u8::MAX;

/// Number of trees advanced together in one interleaved group.
const LANES: usize = 8;

/// Scores numerical trees using exact feature ordinals, falling back to
/// [`Flat`] or [`Naive`] when a model cannot use the compact layout.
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
/// column and at most 32,767 splits per tree. Other models load as [`Flat`],
/// or as [`Naive`] when they exceed Flat's own representation limits, and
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
    engine: Engine,
}

/// Ensemble representation selected once at load time.
#[derive(Debug)]
enum Engine {
    Compact(Compact),
    Fallback(Flat),
    /// Used only when a validated model exceeds Flat's representation limits.
    Unbounded(Naive),
}

/// Four-byte node with adjacent children. A split's children sit at tree-local
/// offsets `left` and `left + 1`. A leaf uses rank 255 and stores its own
/// tree-local offset in `left` so every further step stays there.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Node {
    feature: u8,
    rank: u8,
    left: u16,
}

const _: () = assert!(std::mem::size_of::<Node>() == 4);

impl Node {
    const fn leaf(offset: u16) -> Self {
        Self {
            feature: 0,
            rank: LEAF_RANK,
            left: offset,
        }
    }
}

/// One active input column and its slice of `Compact::cutpoints`.
#[derive(Debug)]
struct Feature {
    column: usize,
    start: usize,
    end: usize,
}

/// Tree bases index both the node array and the parallel terminal values.
///
/// Tree `i` occupies `nodes[bases[i]..]` with its root at local offset 0.
/// `values[bases[i] + offset]` holds the leaf value for a leaf at `offset`
/// and is unused for splits.
#[derive(Debug)]
struct Compact {
    width: usize,
    objective: Objective,
    features: Box<[Feature]>,
    cutpoints: Box<[f64]>,
    bases: Box<[usize]>,
    nodes: Box<[Node]>,
    values: Box<[f64]>,
}

impl Compact {
    /// Require None missing mode, at most 256 active columns, at most
    /// 255 cutpoints per column and representable tree-local offsets.
    fn try_build(model: &Model) -> Option<Self> {
        // Distinct cutpoints per column, with columns in ascending order so
        // ranking reads the row sequentially.
        let mut columns: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for split in model.trees.iter().flat_map(|tree| &tree.splits) {
            if split.missing != MissingType::None || split.threshold.is_nan() {
                return None;
            }
            columns
                .entry(split.feature)
                .or_default()
                .push(canonical(split.threshold));
        }
        if columns.len() > MAX_FEATURES {
            return None;
        }

        let mut features = Vec::with_capacity(columns.len());
        let mut cutpoints = Vec::new();
        let mut ids = BTreeMap::new();
        for (id, (column, mut cuts)) in columns.into_iter().enumerate() {
            cuts.sort_by(f64::total_cmp);
            cuts.dedup();
            if cuts.len() > MAX_CUTPOINTS {
                return None;
            }
            let start = cutpoints.len();
            cutpoints.extend_from_slice(&cuts);
            features.push(Feature {
                column,
                start,
                end: cutpoints.len(),
            });
            ids.insert(column, u8::try_from(id).ok()?);
        }

        let total: usize = model.trees.iter().map(|t| 1 + 2 * t.splits.len()).sum();
        let mut bases = Vec::with_capacity(model.trees.len());
        let mut nodes = Vec::with_capacity(total);
        let mut values = Vec::with_capacity(total);
        for tree in &model.trees {
            bases.push(nodes.len());
            let layout = Layout {
                features: &features,
                cutpoints: &cutpoints,
                ids: &ids,
            };
            layout.push_tree(tree, &mut nodes, &mut values)?;
        }

        let objective = match model.objective {
            Objective::Regression => Objective::Regression,
            Objective::Binary { sigmoid } => Objective::Binary { sigmoid },
        };
        Some(Self {
            width: model.feature_names.len(),
            objective,
            features: features.into_boxed_slice(),
            cutpoints: cutpoints.into_boxed_slice(),
            bases: bases.into_boxed_slice(),
            nodes: nodes.into_boxed_slice(),
            values: values.into_boxed_slice(),
        })
    }

    /// Count cutpoints strictly below each normalized input in stack scratch.
    ///
    /// Near-zero inputs and NaN become `0.0`, matching LightGBM's dense input
    /// path and the `None` missing mode. A split then goes left exactly when
    /// the input is at or below its threshold, that is when the count is at
    /// most the threshold's rank.
    #[inline]
    fn rank_row(&self, row: &[f64], ordinals: &mut [u8; MAX_FEATURES]) {
        for (slot, feature) in ordinals.iter_mut().zip(&self.features) {
            let x = row[feature.column];
            let x = if x.abs() > ZERO_THRESHOLD { x } else { 0.0 };
            let cuts = &self.cutpoints[feature.start..feature.end];
            // At most 255 cutpoints, so the count fits in `u8`.
            *slot = cuts.partition_point(|&cut| cut < x) as u8;
        }
    }

    /// Advance one lane, including completed lanes, without an active check.
    #[inline(always)]
    fn step(&self, base: usize, node: Node, ordinals: &[u8; MAX_FEATURES]) -> Node {
        let right = ordinals[usize::from(node.feature)] > node.rank;
        self.nodes[base + usize::from(node.left) + usize::from(right)]
    }

    /// Walk groups of eight and the remaining trees, adding in file order.
    fn sum(&self, ordinals: &[u8; MAX_FEATURES]) -> f64 {
        let mut sum = 0.0_f64;
        let mut groups = self.bases.chunks_exact(LANES);
        for group in &mut groups {
            let mut lanes: [Node; LANES] = std::array::from_fn(|i| self.nodes[group[i]]);
            while lanes.iter().fold(LEAF_RANK, |all, n| all & n.rank) != LEAF_RANK {
                for (node, &base) in lanes.iter_mut().zip(group) {
                    *node = self.step(base, *node, ordinals);
                }
            }
            for (node, &base) in lanes.iter().zip(group) {
                sum += self.values[base + usize::from(node.left)];
            }
        }
        for &base in groups.remainder() {
            let mut node = self.nodes[base];
            while node.rank != LEAF_RANK {
                node = self.step(base, node, ordinals);
            }
            sum += self.values[base + usize::from(node.left)];
        }
        sum
    }

    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        if row.len() != self.width {
            return Err(Error::row_width(self.width, row.len()));
        }
        let mut ordinals = [0_u8; MAX_FEATURES];
        self.rank_row(row, &mut ordinals);
        Ok(self.sum(&ordinals))
    }
}

/// Load-time lookup from split thresholds to feature ids and ranks.
struct Layout<'a> {
    features: &'a [Feature],
    cutpoints: &'a [f64],
    ids: &'a BTreeMap<usize, u8>,
}

impl Layout<'_> {
    /// Append one tree as a root followed by sibling pairs in depth-first order.
    fn push_tree(&self, tree: &Tree, nodes: &mut Vec<Node>, values: &mut Vec<f64>) -> Option<()> {
        let count = 1 + 2 * tree.splits.len();
        // The largest local offset is `count - 1`.
        u16::try_from(count - 1).ok()?;
        let base = nodes.len();
        nodes.resize(base + count, Node::leaf(0));
        values.resize(base + count, 0.0);

        let root = if tree.splits.is_empty() {
            Child::Leaf(0)
        } else {
            Child::Split(0)
        };
        let mut pending = vec![(&root, 0_usize)];
        let mut next = 1;
        while let Some((child, offset)) = pending.pop() {
            let local = offset as u16;
            nodes[base + offset] = match *child {
                Child::Leaf(leaf) => {
                    values[base + offset] = tree.leaf_values[leaf];
                    Node::leaf(local)
                }
                Child::Split(index) => {
                    let split = &tree.splits[index];
                    let left = next;
                    next += 2;
                    pending.push((&split.right, left + 1));
                    pending.push((&split.left, left));
                    let feature = self.ids[&split.feature];
                    let feature_cuts = &self.features[usize::from(feature)];
                    let cuts = &self.cutpoints[feature_cuts.start..feature_cuts.end];
                    let threshold = canonical(split.threshold);
                    let rank = cuts.partition_point(|&cut| cut < threshold);
                    Node {
                        feature,
                        rank: rank as u8,
                        left: left as u16,
                    }
                }
            };
        }
        Some(())
    }
}

/// Merge signed zeros, which compare equal, into one cutpoint.
fn canonical(threshold: f64) -> f64 {
    if threshold == 0.0 { 0.0 } else { threshold }
}

impl FromStr for Ranked {
    type Err = Error;

    /// Validate the LightGBM model and select the ensemble representation.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let model = Model::from_str(text)?;
        let engine = match Compact::try_build(&model) {
            Some(compact) => Engine::Compact(compact),
            None => {
                drop(model);
                // The model already validated, so a Flat error can only come
                // from Flat's feature index or node capacity limits.
                match Flat::from_str(text) {
                    Ok(flat) => Engine::Fallback(flat),
                    Err(_) => Engine::Unbounded(Naive::from_str(text)?),
                }
            }
        };
        Ok(Self { engine })
    }
}

impl Predictor for Ranked {
    /// Check the full row width and return the ordered raw sum.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        match &self.engine {
            Engine::Compact(compact) => compact.predict_raw(row),
            Engine::Fallback(flat) => flat.predict_raw(row),
            Engine::Unbounded(naive) => naive.predict_raw(row),
        }
    }

    /// Check the row width and apply the objective once to the raw sum.
    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        match &self.engine {
            Engine::Compact(compact) => Ok(compact.objective.apply(compact.predict_raw(row)?)),
            Engine::Fallback(flat) => flat.predict(row),
            Engine::Unbounded(naive) => naive.predict(row),
        }
    }
}

impl Ranked {
    /// Calibration already has its own fallbacks. Build only a distinct layout.
    pub(crate) fn try_compact(model: &Model) -> Option<Self> {
        Some(Self {
            engine: Engine::Compact(Compact::try_build(model)?),
        })
    }
}
