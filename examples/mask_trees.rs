//! Generate a standalone scorer for a fixed numerical LightGBM model.
//!
//! Run `cargo run --release --example mask_trees -- model.txt > scorer.rs`.
//! Include the result with `mod scorer;` and regenerate it when the model changes.
//! The optional `--bucketed` before the path trades extra lookup storage for
//! fewer dependent loads on suitable features. Crowded or unsafe ranges keep
//! the normal rank search. Measure on representative rows before opting in.
//! Without the flag the output is unchanged.
//!
//! Following QuickScorer, number leaves in left-to-right depth-first order.
//! Each right decision clears the left subtree's bits, even at an unreached
//! split. The first surviving leaf in that order is the winning leaf. Masks
//! are emitted bit-reversed, so leaf 0 is the most significant bit and
//! `leading_zeros` yields its slot directly. A sweep over each
//! feature's sorted cuts builds cumulative masks by rank, with separate rows
//! for NaN and near-zero inputs. Prediction intersects one row per used feature.
//!
//! # Generated code
//!
//! For each used feature, the scorer finds the rank of the input among the
//! feature's sorted unique thresholds, the count of thresholds below it. A few
//! thresholds are counted with comparisons. More use a fixed sequence of
//! halving steps over a one-based table padded with `+inf` to a power of two.
//! NaN and values within LightGBM's `kZeroThreshold` of zero select their own
//! rows, so every missing-value mode is exact. One loop ANDs the selected rows
//! into a mask per tree, and the sum adds `LEAVES[offset + leading_zeros]`
//! tree by tree in model order, so raw scores match `spinney::Naive` bit for
//! bit. All constants are written as exact bit patterns.
//!
//! With `--bucketed`, a feature with more than three thresholds may instead
//! use one affine lookup, `((x - min) * scale).clamp(0.0, size - 1) as usize`,
//! into a power-of-two table of at most 512 buckets. The index is monotonic in
//! `x`, and the generator computes each threshold's bucket with the same
//! unfused operations, so every threshold in an earlier bucket is below `x`
//! and every one in a later bucket is not. Each bucket stores that earlier
//! count plus its own thresholds, at most two, padded with `+inf`, and two
//! exact comparisons finish the rank. The smallest size that fits is used.
//! Features with nonfinite thresholds, a range too wide or too narrow for a
//! finite positive scale, or more than two thresholds in some bucket at every
//! size keep the halving search.
//!
//! # Cost and limits
//!
//! Each mask takes 16 bits if every tree has at most 16 leaves, otherwise 32
//! bits. The generated tables may hold at most 1,048,576 entries, counted as
//! trees times the sum over used features of (distinct thresholds + 3), for
//! the rank rows plus the NaN and near-zero rows, plus trees times 16 or 32
//! padded leaf slots. Threshold tables for binary lifting are not counted.
//! Each bucket counts as one entry, and a table is only planned while it fits
//! the remaining budget, so `--bucketed` never accepts a larger model.
//! Models exceeding 32 leaves per tree or this budget are rejected. This
//! tradeoff suits small ensembles.

use spinney::{Child, MissingType, Model, Objective, Split, Tree};
use std::fmt::Write;

/// LightGBM's `kZeroThreshold`, a float32 constant widened to double.
const ZERO_THRESHOLD: f64 = 1e-35_f32 as f64;

/// Most leaves a tree may have, the width of the largest mask word.
const MAX_LEAVES: usize = 32;

/// Most mask and leaf table entries the generated scorer may contain.
const MAX_ENTRIES: usize = 1 << 20;

/// Largest threshold count ranked with a plain sum of comparisons.
const MAX_SUMMED: usize = 3;

/// Most buckets in one feature's rank lookup table.
const MAX_BUCKETS: usize = 512;

/// Exact correction for one bucket, padded with positive infinity.
#[cfg_attr(test, allow(dead_code))]
pub struct Bucket {
    /// Number of distinct cuts mapped to earlier buckets.
    pub prefix: usize,
    /// Original cuts in increasing order, followed by padding.
    pub candidates: [f64; 2],
}

/// A bounded affine index for one feature's sorted distinct cuts.
#[cfg_attr(test, allow(dead_code))]
pub struct BucketTable {
    /// Finite origin subtracted before scaling.
    pub min: f64,
    /// Positive finite multiplier shared with the generated scorer.
    pub scale: f64,
    /// Power-of-two table with at most 512 entries.
    pub buckets: Vec<Bucket>,
}

#[cfg_attr(test, allow(dead_code))]
impl BucketTable {
    /// Try small powers of two within the remaining entry budget.
    /// Return `None` for unsafe ranges or buckets with more than two cuts.
    pub fn build(cuts: &[f64], remaining: usize) -> Option<Self> {
        let (&min, &max) = (cuts.first()?, cuts.last()?);
        if !min.is_finite() || !max.is_finite() {
            return None;
        }
        let range = max - min;
        (0..=MAX_BUCKETS.ilog2())
            .map(|power| 1usize << power)
            .take_while(|&size| size <= remaining)
            .find_map(|size| {
                let scale = size as f64 / range;
                if !scale.is_finite() || scale <= 0.0 {
                    return None;
                }
                let mut buckets: Vec<_> = (0..size)
                    .map(|_| Bucket {
                        prefix: 0,
                        candidates: [f64::INFINITY; 2],
                    })
                    .collect();
                let mut filled = vec![0; size];
                for &cut in cuts {
                    let i = bucket_index(cut, min, scale, size);
                    *buckets[i].candidates.get_mut(filled[i])? = cut;
                    filled[i] += 1;
                }
                let mut prefix = 0;
                for (bucket, n) in buckets.iter_mut().zip(filled) {
                    bucket.prefix = prefix;
                    prefix += n;
                }
                Some(Self {
                    min,
                    scale,
                    buckets,
                })
            })
    }

    /// Emit the table and rank expression using identical, unfused subtract
    /// and multiply operations at generation time and prediction time.
    pub fn emit(&self, feature: usize, out: &mut String, body: &mut String) {
        let size = self.buckets.len();
        let entries: Vec<_> = self
            .buckets
            .iter()
            .map(|b| {
                let [c0, c1] = b.candidates.map(literal);
                format!("({}, {c0}, {c1})", b.prefix)
            })
            .collect();
        writeln!(
            out,
            "\n/// Feature {feature} buckets: earlier cut count, then up to two cuts padded with `+inf`.\n\
             static B{feature}: [(usize, f64, f64); {size}] = [{}];",
            entries.join(", ")
        )
        .unwrap();
        // Rust never contracts the subtract and multiply into a fused
        // multiply-add, so this matches `bucket_index` bit for bit. NaN
        // casts to 0, and the mask only helps elide the bounds check.
        writeln!(
            body,
            "    let b = &B{feature}[((x - {}) * {}).clamp(0.0, {}) as usize & {}];\n\
             \x20   let rank = b.0 + usize::from(b.1 < x) + usize::from(b.2 < x);",
            literal(self.min),
            literal(self.scale),
            literal((size - 1) as f64),
            size - 1
        )
        .unwrap();
    }
}

/// The bucket of a non-NaN `x`, monotonic in `x` for a finite `min` and a
/// positive finite `scale`. The generated scorer repeats these operations.
fn bucket_index(x: f64, min: f64, scale: f64, size: usize) -> usize {
    ((x - min) * scale).clamp(0.0, (size - 1) as f64) as usize
}

/// Generate the same scorer API and enforce the same model limits as
/// [`generate`], trying bounded bucket tables independently per feature.
pub fn generate_bucketed(text: &str) -> Result<String, String> {
    generate_with(text, true)
}

/// Parse a model and emit safe, dependency-free Rust or return a diagnostic.
///
/// The generated `pub fn predict_raw(row: &[f64]) -> Option<f64>` sums exact
/// leaf values in tree order. `pub fn predict(row: &[f64]) -> Option<f64>`
/// applies the objective. Both return `None` for an incorrect row width.
pub fn generate(text: &str) -> Result<String, String> {
    generate_with(text, false)
}

/// Shared generator. With `bucketed`, features with more than
/// [`MAX_SUMMED`] cuts try a [`BucketTable`] counted against the entry budget.
fn generate_with(text: &str, bucketed: bool) -> Result<String, String> {
    let model: Model = text
        .parse()
        .map_err(|e: spinney::ParseError| e.to_string())?;
    for (index, tree) in model.trees.iter().enumerate() {
        let leaves = tree.leaf_values.len();
        if leaves > MAX_LEAVES {
            return Err(format!(
                "tree {index} has {leaves} leaves, but mask_trees supports at most {MAX_LEAVES}"
            ));
        }
    }
    let width = model.feature_names.len();
    let count = model.trees.len();
    let bits: usize = if model.trees.iter().all(|t| t.leaf_values.len() <= 16) {
        16
    } else {
        32
    };
    let features = features(&model);
    let mut entries = features
        .iter()
        .map(|f| f.cuts.len().checked_add(3)?.checked_mul(count))
        .chain([bits.checked_mul(count)])
        .try_fold(0usize, |sum, n| sum.checked_add(n?))
        .filter(|&n| n <= MAX_ENTRIES)
        .ok_or_else(|| {
            format!(
                "model needs more than {MAX_ENTRIES} mask and leaf entries; \
                 use fewer trees or distinct thresholds"
            )
        })?;
    let tables: Vec<_> = features
        .iter()
        .map(|feature| {
            if !bucketed || feature.cuts.len() <= MAX_SUMMED {
                return None;
            }
            let table =
                BucketTable::build(&feature.cuts, (MAX_ENTRIES - entries).min(MAX_BUCKETS))?;
            entries += table.buckets.len();
            Some(table)
        })
        .collect();
    let word = format!("u{bits}");

    let mut out = format!(
        "//! Scorer generated by spinney's `mask_trees` example. Do not edit.
//!
//! Features: {width}. Trees: {count}. Table entries: {entries}.
"
    );
    let mut body = if features.is_empty() {
        format!("    if row.len() != {width} {{\n        return None;\n    }}\n")
    } else {
        format!(
            "    let row = <&[f64; {width}]>::try_from(row).ok()?;\n\
             \x20   let near_zero = f64::from_bits({:#x});\n",
            ZERO_THRESHOLD.to_bits()
        )
    };

    for (feature, table) in features.iter().zip(&tables) {
        let f = feature.index;
        let n = feature.cuts.len();
        writeln!(body, "    let x = row[{f}];").unwrap();
        if let Some(table) = table {
            table.emit(f, &mut out, &mut body);
        } else if n <= MAX_SUMMED {
            let terms: Vec<_> = feature
                .cuts
                .iter()
                .map(|&t| format!("usize::from({} < x)", literal(t)))
                .collect();
            writeln!(body, "    let rank = {};", terms.join(" + ")).unwrap();
        } else {
            // One-based table: after the step of size s, rank counts every
            // threshold at or below index rank, and `+inf` padding never counts.
            let top = 1usize << n.ilog2();
            let len = 2 * top;
            let table: Vec<_> = std::iter::once(f64::NEG_INFINITY)
                .chain(feature.cuts.iter().copied())
                .chain(std::iter::repeat(f64::INFINITY))
                .take(len)
                .map(literal)
                .collect();
            writeln!(
                out,
                "\n/// Sorted unique thresholds of feature {f}, one-based.\nstatic T{f}: [f64; {len}] = [{}];",
                table.join(", ")
            )
            .unwrap();
            writeln!(body, "    let rank = usize::from(T{f}[{top}] < x) * {top};").unwrap();
            let mut step = top / 2;
            while step > 0 {
                let scale = if step == 1 {
                    String::new()
                } else {
                    format!(" * {step}")
                };
                writeln!(
                    body,
                    "    let rank = rank + usize::from(T{f}[(rank + {step}) & {}] < x){scale};",
                    len - 1
                )
                .unwrap();
                step /= 2;
            }
        }
        writeln!(
            body,
            "    let row{f} = if x.abs() <= near_zero {{ {} }} else {{ rank }};\n\
             \x20   let a{f} = &M{f}[if x.is_nan() {{ {} }} else {{ row{f} }}];",
            n + 2,
            n + 1
        )
        .unwrap();

        let rows: Vec<_> = feature
            .rows(&model, bits)
            .iter()
            .map(|row| format!("    [{}],\n", join(row, bits)))
            .collect();
        write!(
            out,
            "\n/// Feature {f} masks by threshold rank 0 to {n}, then NaN, then near zero.\n\
             static M{f}: [[{word}; {count}]; {}] = [\n{}];\n",
            n + 3,
            rows.concat()
        )
        .unwrap();
    }

    if !features.is_empty() {
        let and: Vec<_> = features
            .iter()
            .map(|f| format!("a{}[i]", f.index))
            .collect();
        writeln!(
            body,
            "    let mut masks = [0; {count}];\n\
             \x20   for (i, mask) in masks.iter_mut().enumerate() {{\n\
             \x20       *mask = {};\n    }}",
            and.join(" & ")
        )
        .unwrap();
    }
    body.push_str("    let sum = 0.0_f64;\n");
    for i in 0..count {
        // Without splits every tree is one leaf, the first slot of its block.
        let base = i * bits;
        let leaf = format!("masks[{i}].leading_zeros() as usize & {}", bits - 1);
        let index = match (features.is_empty(), base) {
            (true, _) => base.to_string(),
            (false, 0) => leaf,
            (false, _) => format!("{base} + ({leaf})"),
        };
        writeln!(body, "    let sum = sum + LEAVES[{index}];").unwrap();
    }
    body.push_str("    Some(sum)\n");

    let leaves: Vec<_> = model
        .trees
        .iter()
        .flat_map(|tree| {
            let mut padded = vec![0.0; bits];
            for (slot, leaf) in padded.iter_mut().zip(dfs_leaves(tree)) {
                *slot = tree.leaf_values[leaf];
            }
            padded
        })
        .map(literal)
        .collect();
    let transform = match model.objective {
        Objective::Regression => "    Some(raw)\n".to_string(),
        Objective::Binary { sigmoid } => format!(
            "    let sigmoid = {};\n    Some(1.0 / (1.0 + (-sigmoid * raw).exp()))\n",
            literal(sigmoid)
        ),
    };
    write!(
        out,
        "
/// Leaf values in depth-first order, {bits} slots per tree.
static LEAVES: [f64; {}] = [{}];

/// Sums tree outputs in model order, or returns `None` for a row of the wrong width.
pub fn predict_raw(row: &[f64]) -> Option<f64> {{
{body}}}

/// Applies the model objective to [`predict_raw`].
pub fn predict(row: &[f64]) -> Option<f64> {{
    let raw = predict_raw(row)?;
{transform}}}
",
        leaves.len(),
        leaves.join(", ")
    )
    .unwrap();
    Ok(out)
}

/// One input column with the splits that read it.
struct Feature<'a> {
    index: usize,
    /// Sorted unique thresholds, with `-0.0` and `0.0` merged.
    cuts: Vec<f64>,
    /// Tree index, split, and the mask that clears its left subtree.
    splits: Vec<(usize, &'a Split, u32)>,
}

impl Feature<'_> {
    /// Mask rows for each rank, then NaN, then near zero, one word per tree.
    fn rows(&self, model: &Model, bits: usize) -> Vec<Vec<u32>> {
        let full = u32::MAX >> (32 - bits);
        let count = model.trees.len();
        let mut rows = vec![vec![full; count]; self.cuts.len() + 3];
        // A rank r input lies above the first r cuts, so those splits go right.
        // Sorting the splits by cut index lets each row extend the previous one.
        let mut sorted: Vec<_> = self
            .splits
            .iter()
            .map(|&(tree, split, clear)| (self.rank(split.threshold), tree, clear))
            .collect();
        sorted.sort_unstable();
        let mut events = sorted.into_iter().peekable();
        for rank in 1..=self.cuts.len() {
            let (done, rest) = rows.split_at_mut(rank);
            rest[0].copy_from_slice(&done[rank - 1]);
            while let Some((_, tree, clear)) = events.next_if(|e| e.0 < rank) {
                rest[0][tree] &= clear;
            }
        }
        let nan = self.cuts.len() + 1;
        for &(tree, split, clear) in &self.splits {
            // Normalized near-zero inputs compare as exactly 0.0.
            let zero_left = 0.0 <= split.threshold;
            let (nan_left, near_left) = match split.missing {
                MissingType::None => (zero_left, zero_left),
                MissingType::Zero => (split.default_left, split.default_left),
                MissingType::NaN => (split.default_left, zero_left),
            };
            if !nan_left {
                rows[nan][tree] &= clear;
            }
            if !near_left {
                rows[nan + 1][tree] &= clear;
            }
        }
        rows
    }

    /// Index of `threshold` among the sorted cuts.
    fn rank(&self, threshold: f64) -> usize {
        self.cuts.partition_point(|&t| t < threshold)
    }
}

/// Every feature read by a split, in column order.
fn features(model: &Model) -> Vec<Feature<'_>> {
    let mut features: Vec<Feature> = (0..model.feature_names.len())
        .map(|index| Feature {
            index,
            cuts: Vec::new(),
            splits: Vec::new(),
        })
        .collect();
    for (index, tree) in model.trees.iter().enumerate() {
        if !tree.splits.is_empty() {
            walk(tree, &Child::Split(0), 0, &mut |split, range| {
                let clear = !(((1u64 << range.end) - (1u64 << range.start)) as u32);
                let feature = &mut features[split.feature];
                feature.cuts.push(split.threshold);
                feature.splits.push((index, split, clear));
            });
        }
    }
    features.retain(|f| !f.splits.is_empty());
    for feature in &mut features {
        feature.cuts.sort_by(f64::total_cmp);
        feature.cuts.dedup_by(|a, b| a == b);
    }
    features
}

/// Visit each split with the depth-first leaf range of its left subtree,
/// numbering leaves from `first`, and return the end of the subtree's range.
fn walk<'a>(
    tree: &'a Tree,
    child: &Child,
    first: usize,
    visit: &mut impl FnMut(&'a Split, std::ops::Range<usize>),
) -> usize {
    match *child {
        Child::Leaf(_) => first + 1,
        Child::Split(node) => {
            let split = &tree.splits[node];
            let middle = walk(tree, &split.left, first, visit);
            visit(split, first..middle);
            walk(tree, &split.right, middle, visit)
        }
    }
}

/// Leaf indices of `tree` in depth-first, left-to-right order.
fn dfs_leaves(tree: &Tree) -> Vec<usize> {
    fn push(tree: &Tree, child: &Child, out: &mut Vec<usize>) {
        match *child {
            Child::Leaf(leaf) => out.push(leaf),
            Child::Split(node) => {
                push(tree, &tree.splits[node].left, out);
                push(tree, &tree.splits[node].right, out);
            }
        }
    }
    let mut out = Vec::new();
    let root = if tree.splits.is_empty() {
        Child::Leaf(0)
    } else {
        Child::Split(0)
    };
    push(tree, &root, &mut out);
    out
}

/// Emit mask words bit-reversed within `bits`, so depth-first slot k is
/// bit `bits - 1 - k` and the winning slot is the count of leading zeros.
fn join(row: &[u32], bits: usize) -> String {
    row.iter()
        .map(|w| (w.reverse_bits() >> (32 - bits)).to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// An exact `f64` constant.
fn literal(value: f64) -> String {
    format!("f64::from_bits({:#x})", value.to_bits())
}

/// Read one model path and write the generated Rust module to stdout.
#[cfg_attr(test, allow(dead_code))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let source = match (args.next(), args.next(), args.next()) {
        (Some(path), None, None) => generate(&std::fs::read_to_string(path)?)?,
        (Some(flag), Some(path), None) if flag == "--bucketed" => {
            generate_bucketed(&std::fs::read_to_string(path)?)?
        }
        _ => return Err("usage: mask_trees [--bucketed] <model.txt>".into()),
    };
    print!("{source}");
    Ok(())
}
