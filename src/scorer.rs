//! Single-row inference using multiword leaf masks.

use std::ops::Range;
use std::str::FromStr;

use crate::{
    Child, Error, MissingType, Model, Objective, ParseError, Predictor, Tree, ZERO_THRESHOLD,
};

/// Maximum number of 64-bit bitvector words kept on the stack per stage (8 KiB).
///
/// Trees whose combined bitvectors fit within this budget share a single L1-resident
/// block; any single tree exceeding this budget is sliced into consecutive word chunks
/// of at most `BLOCK_WORDS` words so there is no hard limit on leaves per tree and no
/// heap allocation during prediction.
const BLOCK_WORDS: usize = 1024;

/// A QuickScorer-style ensemble with no fixed limit on leaves per tree.
///
/// Loading prepares the masks so that prediction needs no heap allocation.
#[derive(Debug)]
pub struct Scorer {
    num_features: usize,
    objective: Objective,
    buf_words: usize,
    stages: Box<[Stage]>,
}

#[derive(Debug)]
enum Stage {
    /// One or more consecutive trees (constant and/or splitting) evaluated together
    /// in a single stack bitvector.
    Block(Block),
    /// A single tree requiring more than `BLOCK_WORDS` words, evaluated in
    /// consecutive word slices until the first surviving leaf bit is found.
    GiantTree(GiantTree),
}

#[derive(Debug)]
struct Block {
    total_words: usize,
    features: FeatureTables,
    trees: Box<[TreeMeta]>,
    leaf_values: Box<[f64]>,
}

#[derive(Debug)]
struct GiantTree {
    slices: Box<[WordSlice]>,
    leaf_values: Box<[f64]>,
}

#[derive(Debug)]
struct WordSlice {
    word_count: usize,
    bit_offset: usize,
    features: FeatureTables,
}

#[derive(Debug)]
struct FeatureTables {
    entries: Box<[FeatureTable]>,
    thresholds: Box<[f64]>,
    masks: Box<[MaskEntry]>,
    merged_masks: Box<[WordMask]>,
}

#[derive(Clone, Copy, Debug)]
struct FeatureTable {
    feature_idx: u32,
    split_start: u32,
    split_len: u32,
    nan_start: u32,
    nan_len: u32,
    zero_start: u32,
    zero_len: u32,
}

impl FeatureTable {
    #[inline]
    fn split_range(self) -> Range<usize> {
        let start = self.split_start as usize;
        start..start + self.split_len as usize
    }

    #[inline]
    fn nan_range(self) -> Range<usize> {
        let start = self.nan_start as usize;
        start..start + self.nan_len as usize
    }

    #[inline]
    fn zero_range(self) -> Range<usize> {
        let start = self.zero_start as usize;
        start..start + self.zero_len as usize
    }
}

#[derive(Clone, Copy, Debug)]
struct TreeMeta {
    /// Starting word index within the block bitvector (unused when `word_count == 0`).
    word_offset: u16,
    /// Number of 64-bit words for this tree; `0` denotes a single-leaf constant tree.
    word_count: u16,
    /// Starting index of this tree's traversal-ordered leaf values.
    leaf_offset: u32,
}

/// Compact representation of a contiguous cleared bit range `[start_bit, end_bit)`.
///
/// Most splits in a tree clear bits within a single 64-bit word (`span_and_hi == 0`),
/// reducing application to a single bitwise AND. Splits crossing word boundaries pack
/// the word span and trailing bit count into `span_and_hi`, keeping storage O(1) per
/// split node regardless of tree leaf count.
#[derive(Clone, Copy, Debug)]
struct MaskEntry {
    word_idx: u32,
    /// `0` for single-word masks. Otherwise:
    /// - low 26 bits: `span` (`last_word = word_idx + span`, always `>= 1`)
    /// - high 6 bits: `hi - 1` where `hi` (`1..=64`) is the number of low bits cleared in `last_word`
    span_and_hi: u32,
    /// Exact AND-mask for `word_idx` (both single-word and multi-word first word).
    mask: u64,
}

impl MaskEntry {
    fn from_bit_range(word_base: usize, start_bit: usize, end_bit: usize) -> Result<Self, Error> {
        debug_assert!(start_bit < end_bit);
        let first_word = start_bit / 64;
        let last_word = (end_bit - 1) / 64;
        let lo = (start_bit % 64) as u32;
        let hi = (((end_bit - 1) % 64) + 1) as u32;
        let keep_low = (1u64 << lo) - 1;
        let word_idx = checked_u32(word_base + first_word, "mask word index")?;

        if first_word == last_word {
            let keep_high = (!0u64).checked_shl(hi).unwrap_or(0);
            Ok(Self {
                word_idx,
                span_and_hi: 0,
                mask: keep_low | keep_high,
            })
        } else {
            let span = checked_u32(last_word - first_word, "mask word span")?;
            if span == 0 || span >= (1 << 26) {
                return Err(capacity_error(format!(
                    "mask word span ({span}) exceeds supported range"
                )));
            }
            let hi_minus_1 = hi - 1;
            Ok(Self {
                word_idx,
                span_and_hi: span | (hi_minus_1 << 26),
                mask: keep_low,
            })
        }
    }

    #[inline]
    fn apply(self, bitvec: &mut [u64]) {
        let first = self.word_idx as usize;
        bitvec[first] &= self.mask;
        if self.span_and_hi != 0 {
            let span = (self.span_and_hi & ((1 << 26) - 1)) as usize;
            let hi = (self.span_and_hi >> 26) + 1;
            let last = first + span;
            for word in &mut bitvec[first + 1..last] {
                *word = 0;
            }
            let last_mask = (!0u64).checked_shl(hi).unwrap_or(0);
            bitvec[last] &= last_mask;
        }
    }
}

/// Pre-merged single-word mask used for static `NaN` and near-zero default branches.
#[derive(Clone, Copy, Debug)]
struct WordMask {
    word_idx: u32,
    mask: u64,
}

struct FlattenedSplit {
    feature: usize,
    threshold: f64,
    nan_right: bool,
    zero_right: bool,
    left_start: usize,
    left_end: usize,
}

struct FlattenedTree {
    word_count: usize,
    ordered_leaves: Vec<f64>,
    splits: Vec<FlattenedSplit>,
}

struct PendingSplit {
    feature: u32,
    threshold: f64,
    nan_right: bool,
    zero_right: bool,
    mask: MaskEntry,
}

impl FromStr for Scorer {
    type Err = Error;

    /// Prepare a scorer from a numerical LightGBM text model.
    /// Return an error for invalid models or unsupported features.
    fn from_str(model: &str) -> Result<Self, Self::Err> {
        Self::from_str_with_block_words(model, BLOCK_WORDS)
    }
}

impl Scorer {
    fn from_str_with_block_words(model: &str, max_block_words: usize) -> Result<Self, Error> {
        debug_assert!(max_block_words > 0 && max_block_words <= BLOCK_WORDS);

        let parsed = model.parse::<Model>()?;
        let num_features = parsed.feature_names.len();

        let mut stages = Vec::new();
        let mut buf_words = 0usize;

        let mut block_trees: Vec<TreeMeta> = Vec::new();
        let mut block_leaves: Vec<f64> = Vec::new();
        let mut block_words = 0usize;
        let mut block_splits: Vec<PendingSplit> = Vec::new();

        let flush_block = |stages: &mut Vec<Stage>,
                           buf_words: &mut usize,
                           block_trees: &mut Vec<TreeMeta>,
                           block_leaves: &mut Vec<f64>,
                           block_words: &mut usize,
                           block_splits: &mut Vec<PendingSplit>|
         -> Result<(), Error> {
            if block_trees.is_empty() {
                return Ok(());
            }
            let total_words = *block_words;
            *buf_words = (*buf_words).max(total_words);
            let features = compile_features(total_words, block_splits)?;
            stages.push(Stage::Block(Block {
                total_words,
                features,
                trees: std::mem::take(block_trees).into_boxed_slice(),
                leaf_values: std::mem::take(block_leaves).into_boxed_slice(),
            }));
            *block_words = 0;
            Ok(())
        };

        for tree in &parsed.trees {
            let flat = flatten_tree(tree);

            if flat.word_count > max_block_words {
                flush_block(
                    &mut stages,
                    &mut buf_words,
                    &mut block_trees,
                    &mut block_leaves,
                    &mut block_words,
                    &mut block_splits,
                )?;
                let giant = build_giant_tree(flat, max_block_words)?;
                for slice in &giant.slices {
                    buf_words = buf_words.max(slice.word_count);
                }
                stages.push(Stage::GiantTree(giant));
                continue;
            }

            if flat.word_count > 0 && block_words + flat.word_count > max_block_words {
                flush_block(
                    &mut stages,
                    &mut buf_words,
                    &mut block_trees,
                    &mut block_leaves,
                    &mut block_words,
                    &mut block_splits,
                )?;
            }

            let word_offset = block_words;
            let leaf_offset = block_leaves.len();
            block_leaves.extend_from_slice(&flat.ordered_leaves);
            block_trees.push(TreeMeta {
                word_offset: checked_u16(word_offset, "block word offset")?,
                word_count: checked_u16(flat.word_count, "tree word count")?,
                leaf_offset: checked_u32(leaf_offset, "block leaf offset")?,
            });
            for split in flat.splits {
                let feature = checked_u32(split.feature, "split feature index")?;
                let mask =
                    MaskEntry::from_bit_range(word_offset, split.left_start, split.left_end)?;
                block_splits.push(PendingSplit {
                    feature,
                    threshold: normalize_zero(split.threshold),
                    nan_right: split.nan_right,
                    zero_right: split.zero_right,
                    mask,
                });
            }
            block_words += flat.word_count;
        }

        flush_block(
            &mut stages,
            &mut buf_words,
            &mut block_trees,
            &mut block_leaves,
            &mut block_words,
            &mut block_splits,
        )?;

        Ok(Self {
            num_features,
            objective: parsed.objective,
            buf_words,
            stages: stages.into_boxed_slice(),
        })
    }

    fn eval_stages(&self, row: &[f64], bitvec: &mut [u64]) -> f64 {
        let mut sum = 0.0_f64;
        let mut dirty = false;

        for stage in &self.stages {
            match stage {
                Stage::Block(block) => {
                    if block.total_words > 0 {
                        let buf = &mut bitvec[..block.total_words];
                        if dirty {
                            buf.fill(!0u64);
                        }
                        dirty = true;
                        eval_features(buf, row, &block.features);
                        for tree in &block.trees {
                            let leaf_offset = tree.leaf_offset as usize;
                            let leaf_val = match tree.word_count {
                                0 => block.leaf_values[leaf_offset],
                                1 => {
                                    let bit = buf[tree.word_offset as usize].trailing_zeros();
                                    block.leaf_values[leaf_offset + bit as usize]
                                }
                                2 => {
                                    let base = tree.word_offset as usize;
                                    let w0 = buf[base];
                                    let bit = if w0 != 0 {
                                        w0.trailing_zeros() as usize
                                    } else {
                                        64 + buf[base + 1].trailing_zeros() as usize
                                    };
                                    block.leaf_values[leaf_offset + bit]
                                }
                                wc => {
                                    let base = tree.word_offset as usize;
                                    let mut bit = 0usize;
                                    for (i, &w) in buf[base..base + wc as usize].iter().enumerate()
                                    {
                                        if w != 0 {
                                            bit = i * 64 + w.trailing_zeros() as usize;
                                            break;
                                        }
                                    }
                                    block.leaf_values[leaf_offset + bit]
                                }
                            };
                            sum += leaf_val;
                        }
                    } else {
                        for tree in &block.trees {
                            sum += block.leaf_values[tree.leaf_offset as usize];
                        }
                    }
                }
                Stage::GiantTree(giant) => {
                    for slice in &giant.slices {
                        let buf = &mut bitvec[..slice.word_count];
                        if dirty {
                            buf.fill(!0u64);
                        }
                        dirty = true;
                        eval_features(buf, row, &slice.features);
                        if let Some((i, &w)) = buf.iter().enumerate().find(|&(_, &w)| w != 0) {
                            let rank = slice.bit_offset + i * 64 + w.trailing_zeros() as usize;
                            sum += giant.leaf_values[rank];
                            break;
                        }
                    }
                }
            }
        }

        sum
    }
}

impl Predictor for Scorer {
    /// Select one leaf per tree and sum its value in model order.
    fn predict_raw(&self, row: &[f64]) -> Result<f64, Error> {
        if row.len() != self.num_features {
            return Err(Error::row_width(self.num_features, row.len()));
        }
        Ok(match self.buf_words {
            0 => self.eval_stages(row, &mut []),
            1..=16 => self.eval_stages(row, &mut [!0u64; 16]),
            17..=64 => self.eval_stages(row, &mut [!0u64; 64]),
            65..=256 => self.eval_stages(row, &mut [!0u64; 256]),
            _ => self.eval_stages(row, &mut [!0u64; BLOCK_WORDS]),
        })
    }

    /// Apply the loaded objective to the raw score.
    fn predict(&self, row: &[f64]) -> Result<f64, Error> {
        let raw = self.predict_raw(row)?;
        Ok(self.objective.apply(raw))
    }
}

/// Number leaves from left to right. Each decision to go right eliminates
/// one contiguous range, its left subtree. The first surviving bit is the
/// selected leaf. The shared parser has already validated the topology.
fn flatten_tree(tree: &Tree) -> FlattenedTree {
    if tree.splits.is_empty() {
        return FlattenedTree {
            word_count: 0,
            ordered_leaves: tree.leaf_values.clone(),
            splits: Vec::new(),
        };
    }

    enum Visit<'a> {
        Enter(&'a Child),
        AfterLeft { node: usize, left_start: usize },
    }

    let mut ordered_leaves = Vec::with_capacity(tree.leaf_values.len());
    let mut splits = Vec::with_capacity(tree.splits.len());
    let mut stack = vec![Visit::Enter(&Child::Split(0))];
    while let Some(frame) = stack.pop() {
        match frame {
            Visit::Enter(Child::Leaf(index)) => ordered_leaves.push(tree.leaf_values[*index]),
            Visit::Enter(Child::Split(node)) => {
                stack.push(Visit::AfterLeft {
                    node: *node,
                    left_start: ordered_leaves.len(),
                });
                stack.push(Visit::Enter(&tree.splits[*node].left));
            }
            Visit::AfterLeft { node, left_start } => {
                let split = &tree.splits[node];
                // NaN is compared as zero in None mode. Zero mode routes
                // both NaN and zero to the default child.
                let nan_right = match split.missing {
                    MissingType::None => 0.0 > split.threshold,
                    MissingType::Zero | MissingType::NaN => !split.default_left,
                };
                let zero_right = match split.missing {
                    MissingType::Zero => !split.default_left,
                    MissingType::None | MissingType::NaN => 0.0 > split.threshold,
                };
                splits.push(FlattenedSplit {
                    feature: split.feature,
                    threshold: split.threshold,
                    nan_right,
                    zero_right,
                    left_start,
                    left_end: ordered_leaves.len(),
                });
                stack.push(Visit::Enter(&split.right));
            }
        }
    }
    FlattenedTree {
        word_count: ordered_leaves.len().div_ceil(64),
        ordered_leaves,
        splits,
    }
}

fn build_giant_tree(flat: FlattenedTree, max_block_words: usize) -> Result<GiantTree, Error> {
    let mut slices = Vec::new();
    let mut pending: Vec<PendingSplit> = Vec::new();

    let mut start_word = 0;
    while start_word < flat.word_count {
        let end_word = (start_word + max_block_words).min(flat.word_count);
        let word_count = end_word - start_word;
        let bit_start = start_word * 64;
        let bit_end = end_word * 64;

        for split in &flat.splits {
            let clamped_start = split.left_start.max(bit_start);
            let clamped_end = split.left_end.min(bit_end);
            if clamped_start < clamped_end {
                let feature = checked_u32(split.feature, "split feature index")?;
                let mask = MaskEntry::from_bit_range(
                    0,
                    clamped_start - bit_start,
                    clamped_end - bit_start,
                )?;
                pending.push(PendingSplit {
                    feature,
                    threshold: normalize_zero(split.threshold),
                    nan_right: split.nan_right,
                    zero_right: split.zero_right,
                    mask,
                });
            }
        }

        let features = compile_features(word_count, &mut pending)?;
        slices.push(WordSlice {
            word_count,
            bit_offset: bit_start,
            features,
        });
        start_word = end_word;
    }

    Ok(GiantTree {
        slices: slices.into_boxed_slice(),
        leaf_values: flat.ordered_leaves.into_boxed_slice(),
    })
}

fn compile_features(
    total_words: usize,
    pending: &mut Vec<PendingSplit>,
) -> Result<FeatureTables, Error> {
    let mut entries = Vec::new();
    let mut thresholds = Vec::new();
    let mut masks = Vec::new();
    let mut merged_masks = Vec::new();

    if pending.is_empty() {
        return Ok(FeatureTables {
            entries: entries.into_boxed_slice(),
            thresholds: thresholds.into_boxed_slice(),
            masks: masks.into_boxed_slice(),
            merged_masks: merged_masks.into_boxed_slice(),
        });
    }

    let mut scratch = vec![!0u64; total_words];
    let mut nan_entries: Vec<MaskEntry> = Vec::new();
    let mut zero_entries: Vec<MaskEntry> = Vec::new();

    pending.sort_unstable_by(|a, b| {
        a.feature
            .cmp(&b.feature)
            .then_with(|| a.threshold.total_cmp(&b.threshold))
            .then_with(|| a.mask.word_idx.cmp(&b.mask.word_idx))
            .then_with(|| a.mask.span_and_hi.cmp(&b.mask.span_and_hi))
    });

    let mut i = 0;
    while i < pending.len() {
        let feature_idx = pending[i].feature;
        let mut j = i + 1;
        while j < pending.len() && pending[j].feature == feature_idx {
            j += 1;
        }

        let group = &pending[i..j];
        let (split_start, split_len) = push_sorted_splits(group, &mut thresholds, &mut masks)?;

        nan_entries.clear();
        zero_entries.clear();

        // LightGBM's dense prediction path (RowPairFunctionFromDenseMatrix) drops
        // values with |x| <= kZeroThreshold so every near-zero input reaches
        // Tree::NumericalDecision as 0.0 for all missing-value modes.
        for split in group {
            if split.nan_right {
                nan_entries.push(split.mask);
            }
            if split.zero_right {
                zero_entries.push(split.mask);
            }
        }

        let (nan_start, nan_len) =
            push_merged_masks(&nan_entries, &mut scratch, &mut merged_masks)?;
        let (zero_start, zero_len) =
            push_merged_masks(&zero_entries, &mut scratch, &mut merged_masks)?;

        entries.push(FeatureTable {
            feature_idx,
            split_start,
            split_len,
            nan_start,
            nan_len,
            zero_start,
            zero_len,
        });

        i = j;
    }

    pending.clear();

    Ok(FeatureTables {
        entries: entries.into_boxed_slice(),
        thresholds: thresholds.into_boxed_slice(),
        masks: masks.into_boxed_slice(),
        merged_masks: merged_masks.into_boxed_slice(),
    })
}

fn push_sorted_splits(
    splits: &[PendingSplit],
    thresholds: &mut Vec<f64>,
    masks: &mut Vec<MaskEntry>,
) -> Result<(u32, u32), Error> {
    let start = thresholds.len();
    let start_u32 = checked_u32(start, "threshold table offset")?;
    if splits.is_empty() {
        return Ok((start_u32, 0));
    }

    for split in splits {
        let thresh = split.threshold;
        let mask = split.mask;
        // Coalesce adjacent single-word masks added during this call that share
        // the same numeric threshold and target word so runtime applies one AND.
        if thresholds.len() > start {
            let last_idx = thresholds.len() - 1;
            let last_mask = &mut masks[last_idx];
            if thresholds[last_idx] == thresh
                && last_mask.span_and_hi == 0
                && mask.span_and_hi == 0
                && last_mask.word_idx == mask.word_idx
            {
                last_mask.mask &= mask.mask;
                continue;
            }
        }
        thresholds.push(thresh);
        masks.push(mask);
    }

    let len = checked_u32(thresholds.len() - start, "threshold table length")?;
    Ok((start_u32, len))
}

fn push_merged_masks(
    entries: &[MaskEntry],
    scratch: &mut [u64],
    out: &mut Vec<WordMask>,
) -> Result<(u32, u32), Error> {
    let start = out.len();
    let start_u32 = checked_u32(start, "merged mask table offset")?;
    if entries.is_empty() {
        return Ok((start_u32, 0));
    }

    scratch.fill(!0u64);
    for &entry in entries {
        entry.apply(scratch);
    }
    for (word_idx, &mask) in scratch.iter().enumerate() {
        if mask != !0u64 {
            out.push(WordMask {
                word_idx: checked_u32(word_idx, "merged mask word index")?,
                mask,
            });
        }
    }

    let len = checked_u32(out.len() - start, "merged mask table length")?;
    Ok((start_u32, len))
}

#[inline]
fn normalize_zero(value: f64) -> f64 {
    if value == 0.0 { 0.0 } else { value }
}

fn capacity_error(message: String) -> Error {
    ParseError::Unsupported(message).into()
}

fn checked_u16(value: usize, what: &str) -> Result<u16, Error> {
    u16::try_from(value).map_err(|_| capacity_error(format!("{what} ({value}) exceeds u16::MAX")))
}

fn checked_u32(value: usize, what: &str) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| capacity_error(format!("{what} ({value}) exceeds u32::MAX")))
}

#[inline]
fn eval_features(bitvec: &mut [u64], row: &[f64], tables: &FeatureTables) {
    for feat in &tables.entries {
        let x = row[feat.feature_idx as usize];
        if x.abs() > ZERO_THRESHOLD {
            let range = feat.split_range();
            apply_thresholds(
                bitvec,
                &tables.thresholds[range.clone()],
                &tables.masks[range],
                x,
            );
        } else if x.is_nan() {
            apply_word_masks(bitvec, &tables.merged_masks[feat.nan_range()]);
        } else {
            apply_word_masks(bitvec, &tables.merged_masks[feat.zero_range()]);
        }
    }
}

#[inline]
fn apply_word_masks(bitvec: &mut [u64], masks: &[WordMask]) {
    for &wm in masks {
        bitvec[wm.word_idx as usize] &= wm.mask;
    }
}

#[inline]
fn apply_thresholds(bitvec: &mut [u64], thresholds: &[f64], masks: &[MaskEntry], x: f64) {
    if x <= thresholds[0] {
        return;
    }
    let count = if x > thresholds[thresholds.len() - 1] {
        thresholds.len()
    } else if thresholds.len() <= 16 {
        let mut i = 1;
        while i < thresholds.len() && thresholds[i] < x {
            i += 1;
        }
        i
    } else {
        thresholds.partition_point(|&t| t < x)
    };
    for &entry in &masks[..count] {
        entry.apply(bitvec);
    }
}
