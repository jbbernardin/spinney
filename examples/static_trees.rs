//! Generate a standalone Rust scorer for a fixed, small numerical LightGBM model.
//!
//! Run `cargo run --release --example static_trees -- model.txt > scorer.rs`
//! and include the file with `mod scorer;`. Regenerate it when the model changes.
//! Large ensembles can be expensive to compile.
//!
//! # Generated code
//!
//! The output is safe Rust with no dependencies. It exposes
//! `pub fn predict_raw(row: &[f64]) -> Option<f64>` and
//! `pub fn predict(row: &[f64]) -> Option<f64>`, both returning `None` when the
//! row width differs from the model's feature count. Each tree becomes nested
//! `if` expressions over local feature values, and every threshold, leaf value
//! and sigmoid scale is written as `f64::from_bits` so constants are exact.
//! Trees are added to `0.0` one at a time in file order, so raw scores match
//! [`spinney::Naive`] bit for bit.
//!
//! Missing values follow the same rules as the library. A split whose `NaN`
//! route is known compiles to `x <= t` or `!(x > t)`. LightGBM's near-zero
//! normalization is computed once per feature per block, only for features with a
//! split whose threshold lies in `[-kZeroThreshold, kZeroThreshold)`, the only
//! range where it can change the outcome. Zero-as-missing splits share one
//! hoisted `|x| > kZeroThreshold` predicate per feature in each block.
//!
//! Paths deeper than 32 splits continue in helper functions, so the compiler
//! never sees deeply nested expressions. The default scorer computes derived
//! features once per prediction. With blocks, each block computes its own
//! features once and shares them with its helpers. The generator emits only
//! numeric model data. Feature names and other model text are excluded.
//!
//! # Blocks
//!
//! `static_trees --block-trees N model.txt` (or [`generate_with_blocks`])
//! splits the ensemble into `#[inline(never)]` functions of at most `N`
//! consecutive trees. `predict_raw` checks the width once and threads a single
//! `f64` sum through the blocks in order, and each block adds its trees one at
//! a time, so the result is the same left fold as the default output. Each
//! block loads and derives only the feature values its own trees read, and
//! its deep-subtree helpers take a block-specific features struct. Smaller
//! functions may reduce register pressure and compile time. The best `N`
//! depends on the model and must be measured.
//!
//! # Experimental constant pooling
//!
//! `static_trees --pool leaves|thresholds|all model.txt` selects which model
//! constants to share in static arrays. Without this option constants stay
//! inline. Measure code size and latency on the target machine.
//!
//! # Limitations
//!
//! - Supports exactly the models `spinney::Model` accepts.
//! - Code size grows with the total number of leaves, and so does compile time.
//!   The approach suits small, fixed models, not large or frequently updated ones.

use spinney::{Child, MissingType, Model, Objective, Split, Tree};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Nesting depth after which a subtree moves into its own function.
const MAX_INLINE_DEPTH: usize = 32;

/// LightGBM's `kZeroThreshold`, a float32 constant widened to double.
const ZERO_THRESHOLD: f64 = 1e-35_f32 as f64;

/// Which constants the optional `--pool` experiment stores in static arrays.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub enum PoolMode {
    Leaves,
    Thresholds,
    All,
}

/// Generator-side table of exact constants shared across trees and helpers.
#[derive(Default)]
#[allow(dead_code)]
pub(crate) struct ValuePool {
    indices: BTreeMap<u64, usize>,
    values: Vec<f64>,
}

#[allow(dead_code)]
impl ValuePool {
    /// Return a stable, dense index, sharing entries only for identical bits.
    pub(crate) fn intern(&mut self, _value: f64) -> usize {
        todo!("intern model constants by their f64 bits")
    }

    /// Return the unique constants in array index order for emission.
    pub(crate) fn values(&self) -> &[f64] {
        todo!("provide the indexed constants")
    }
}

/// Generate the same scorer API as [`generate`] with selected constants pooled.
/// Emit exact `from_bits` entries, bind each array reference through
/// `std::hint::black_box` once in `predict_raw`, and pass it to helpers
/// for constant-index loads.
#[allow(dead_code)]
pub fn generate_with_pool(_text: &str, _mode: PoolMode) -> Result<String, String> {
    todo!("generate a pooled scorer")
}

/// Parse model text with `spinney::Model` and emit safe, self-contained Rust.
///
/// The generated `pub fn predict_raw(row: &[f64]) -> Option<f64>` sums trees
/// in file order. `pub fn predict(row: &[f64]) -> Option<f64>` also applies the
/// objective. Both return `None` unless the row includes every training column
/// and no extra columns. Invalid or unsupported models return a diagnostic.
pub fn generate(text: &str) -> Result<String, String> {
    let model = parse(text)?;
    let width = model.feature_names.len();
    let mut generator = Generator::new(&model);

    // The entry point inlines the top of every tree.
    let trees = generator.trees(0..model.trees.len(), "Features");
    let mut entry = if trees.computed.is_empty() {
        format!("    if row.len() != {width} {{\n        return None;\n    }}\n")
    } else {
        format!("    let row = <&[f64; {width}]>::try_from(row).ok()?;\n")
    };
    entry += &trees.setup;
    entry.push_str("    let sum = 0.0_f64;\n");
    entry += &trees.code;
    entry.push_str("    Some(sum)\n");

    Ok(generator.finish(&entry, &trees.features, &trees.helpers))
}

/// Generate a scorer with the same interface and errors as [`generate`].
///
/// Each non-inlined block folds at most `block_trees` consecutive trees into
/// the incoming `f64` sum, preserving file order and rounding at every step.
/// Zero is invalid. A limit larger than the ensemble fits it in one block.
pub fn generate_with_blocks(text: &str, block_trees: usize) -> Result<String, String> {
    if block_trees == 0 {
        return Err("block size must be at least one tree".to_string());
    }
    let model = parse(text)?;
    let width = model.feature_names.len();
    let count = model.trees.len();
    let mut generator = Generator::new(&model);

    let mut entry = if count == 0 {
        format!("    if row.len() != {width} {{\n        return None;\n    }}\n")
    } else {
        format!("    let row = <&[f64; {width}]>::try_from(row).ok()?;\n")
    };
    entry.push_str("    let sum = 0.0_f64;\n");
    let mut items = String::new();
    for (block, start) in (0..count).step_by(block_trees).enumerate() {
        let end = start.saturating_add(block_trees).min(count);
        let trees = generator.trees(start..end, &format!("Block{block}Features"));
        writeln!(entry, "    let sum = block{block}(row, sum);").unwrap();
        // Each block loads and derives only the feature values it reads.
        let row = if trees.computed.is_empty() {
            "_row"
        } else {
            "row"
        };
        write!(
            items,
            "{}\n/// Adds trees {start} to {last} to `sum`, one at a time in model order.\n#[inline(never)]\nfn block{block}({row}: &[f64; {width}], sum: f64) -> f64 {{\n{}{}    sum\n}}\n{}",
            trees.features,
            trees.setup,
            trees.code,
            trees.helpers,
            last = end - 1,
        )
        .unwrap();
    }
    entry.push_str("    Some(sum)\n");

    Ok(generator.finish(&entry, "", &items))
}

fn parse(text: &str) -> Result<Model, String> {
    text.parse().map_err(|e: spinney::ParseError| e.to_string())
}

/// Source for a run of consecutive trees, each folded into a local `sum`.
struct Trees {
    /// Feature index to every derived value the trees and their helpers read.
    computed: BTreeMap<usize, Uses>,
    /// Bindings for the derived values, plus the struct passed to helpers.
    setup: String,
    /// One `let sum = sum + ...;` statement per tree.
    code: String,
    /// The definition of the struct passed to helpers, if any.
    features: String,
    /// Helper functions continuing subtrees cut off at the depth limit.
    helpers: String,
}

/// Source for one function body and the feature locals it reads.
#[derive(Default)]
struct Body {
    code: String,
    /// Feature index to the derived values the body reads for that feature.
    used: BTreeMap<usize, Uses>,
}

/// Values derived from one feature, each computed once per function body.
#[derive(Default, Clone, Copy)]
struct Uses {
    /// `v{f}`: the value with `[-Z, Z]` mapped to `0.0`, as `Naive` compares it.
    normalized: bool,
    /// `p{f}`: whether the value is neither `NaN` nor near zero.
    present: bool,
    /// `x{f}`: the raw value.
    raw: bool,
}

impl Uses {
    fn merge(&mut self, other: Uses) {
        self.normalized |= other.normalized;
        self.present |= other.present;
        self.raw |= other.raw;
    }
}

struct Generator<'a> {
    model: &'a Model,
    /// Subtrees, as (tree, split) pairs, still waiting for a helper function.
    pending: Vec<(usize, usize)>,
    uses_zero: bool,
}

impl<'a> Generator<'a> {
    fn new(model: &'a Model) -> Self {
        Generator {
            model,
            pending: Vec::new(),
            uses_zero: false,
        }
    }

    /// Emit trees `range`, inlining the top of each, with helpers that take
    /// their shared feature values as a struct named `features_type`.
    fn trees(&mut self, range: std::ops::Range<usize>, features_type: &str) -> Trees {
        let mut body = Body::default();
        for index in range {
            let tree = &self.model.trees[index];
            body.code.push_str("    let sum = sum + ");
            if tree.splits.is_empty() {
                body.code.push_str(&literal(tree.leaf_values[0]));
            } else {
                self.subtree(&mut body, index, &Child::Split(0), 0, 1);
            }
            body.code.push_str(";\n");
        }

        // Helpers continue subtrees that were cut off at the depth limit.
        let mut helper_bodies = Vec::new();
        while let Some((tree, node)) = self.pending.pop() {
            let mut helper = Body::default();
            helper.code.push_str("    ");
            self.subtree(&mut helper, tree, &Child::Split(node), 0, 1);
            helper.code.push('\n');
            helper_bodies.push((helper_name(tree, node), helper));
        }

        // Helpers read derived values computed once by the caller, passed in
        // a struct, so helpers never repeat normalization within a block.
        let mut shared: BTreeMap<usize, Uses> = BTreeMap::new();
        for (_, helper) in &helper_bodies {
            for (&f, &uses) in &helper.used {
                shared.entry(f).or_default().merge(uses);
            }
        }
        let mut computed = body.used;
        for (&f, &uses) in &shared {
            computed.entry(f).or_default().merge(uses);
        }

        let mut setup = prelude(&computed);
        let mut features = String::new();
        if !helper_bodies.is_empty() {
            let fields = names(&shared);
            writeln!(
                setup,
                "    let features = &{features_type} {{ {} }};",
                fields.join(", ")
            )
            .unwrap();
            write!(
                features,
                "\n/// Feature values shared with the helper functions.\nstruct {features_type} {{\n"
            )
            .unwrap();
            for name in &fields {
                let ty = if name.starts_with('p') { "bool" } else { "f64" };
                writeln!(features, "    {name}: {ty},").unwrap();
            }
            features.push_str("}\n");
        }

        let mut helpers = String::new();
        for (name, helper) in &helper_bodies {
            write!(
                helpers,
                "\nfn {name}(features: &{features_type}) -> f64 {{\n    let {features_type} {{ {}, .. }} = *features;\n{}}}\n",
                names(&helper.used).join(", "),
                helper.code
            )
            .unwrap();
        }

        Trees {
            computed,
            setup,
            code: body.code,
            features,
            helpers,
        }
    }

    /// Assemble the scorer around the body of `predict_raw`.
    fn finish(&self, entry: &str, features: &str, items: &str) -> String {
        let model = self.model;
        let width = model.feature_names.len();
        let transform = match model.objective {
            Objective::Regression => "    Some(raw)\n".to_string(),
            Objective::Binary { sigmoid } => format!(
                "    let sigmoid = {};\n    Some(1.0 / (1.0 + (-sigmoid * raw).exp()))\n",
                literal(sigmoid)
            ),
        };
        let zero = if self.uses_zero {
            format!(
                "\n/// LightGBM's `kZeroThreshold`.\nconst ZERO: f64 = {};\n",
                literal(ZERO_THRESHOLD)
            )
        } else {
            String::new()
        };

        format!(
            "//! Scorer generated by spinney's `static_trees` example. Do not edit.
//!
//! Features: {width}. Trees: {trees}.
#![allow(clippy::collapsible_else_if, clippy::neg_cmp_op_on_partial_ord)]
{zero}{features}
/// Sums tree outputs in model order, or returns `None` for a row of the wrong width.
pub fn predict_raw(row: &[f64]) -> Option<f64> {{
{entry}}}

/// Applies the model objective to [`predict_raw`].
pub fn predict(row: &[f64]) -> Option<f64> {{
    let raw = predict_raw(row)?;
{transform}}}
{items}",
            trees = model.trees.len(),
        )
    }

    /// Emit `child` as an expression, outlining it once `depth` hits the limit.
    fn subtree(
        &mut self,
        body: &mut Body,
        tree: usize,
        child: &Child,
        depth: usize,
        indent: usize,
    ) {
        let model = self.model;
        let nodes: &Tree = &model.trees[tree];
        match *child {
            Child::Leaf(leaf) => body.code.push_str(&literal(nodes.leaf_values[leaf])),
            Child::Split(node) if depth == MAX_INLINE_DEPTH => {
                self.pending.push((tree, node));
                write!(body.code, "{}(features)", helper_name(tree, node)).unwrap();
            }
            Child::Split(node) => {
                let split = &nodes.splits[node];
                let pad = "    ".repeat(indent);
                let condition = self.condition(body, split);
                write!(body.code, "if {condition} {{\n{pad}    ").unwrap();
                self.subtree(body, tree, &split.left, depth + 1, indent + 1);
                write!(body.code, "\n{pad}}} else {{\n{pad}    ").unwrap();
                self.subtree(body, tree, &split.right, depth + 1, indent + 1);
                write!(body.code, "\n{pad}}}").unwrap();
            }
        }
    }

    /// A boolean expression that is true exactly when `Naive` would go left.
    fn condition(&mut self, body: &mut Body, split: &Split) -> String {
        let f = split.feature;
        let t = literal(split.threshold);
        let nan_left = match split.missing {
            MissingType::Zero => {
                // NaN and |x| <= kZeroThreshold take the default direction.
                self.uses_zero = true;
                let uses = body.used.entry(f).or_default();
                uses.present = true;
                uses.raw = true;
                return if split.default_left {
                    format!("!(p{f} && x{f} > {t})")
                } else {
                    format!("p{f} && x{f} <= {t}")
                };
            }
            MissingType::None => 0.0 <= split.threshold,
            MissingType::NaN => split.default_left,
        };
        // Mapping [-Z, Z] to 0.0 only changes `x <= t` when t is in [-Z, Z).
        let normalize = -ZERO_THRESHOLD <= split.threshold && split.threshold < ZERO_THRESHOLD;
        let var = if normalize {
            self.uses_zero = true;
            body.used.entry(f).or_default().normalized = true;
            'v'
        } else {
            body.used.entry(f).or_default().raw = true;
            'x'
        };
        // `x <= t` is false for NaN and `!(x > t)` is true, otherwise they agree.
        if nan_left {
            format!("!({var}{f} > {t})")
        } else {
            format!("{var}{f} <= {t}")
        }
    }
}

/// Bind each derived feature value once, before any tree is walked.
fn prelude(used: &BTreeMap<usize, Uses>) -> String {
    let mut out = String::new();
    for (&f, &uses) in used {
        writeln!(out, "    let x{f} = row[{f}];").unwrap();
        if uses.present {
            writeln!(out, "    let p{f} = x{f}.abs() > ZERO;").unwrap();
        }
        if uses.normalized {
            writeln!(
                out,
                "    let v{f} = if x{f}.abs() <= ZERO {{ 0.0 }} else {{ x{f} }};"
            )
            .unwrap();
        }
    }
    out
}

/// The local names a body reads: `x{f}` for raw values plus `p{f}` and `v{f}`.
fn names(used: &BTreeMap<usize, Uses>) -> Vec<String> {
    let mut out = Vec::new();
    for (&f, &uses) in used {
        if uses.raw {
            out.push(format!("x{f}"));
        }
        if uses.present {
            out.push(format!("p{f}"));
        }
        if uses.normalized {
            out.push(format!("v{f}"));
        }
    }
    out
}

fn helper_name(tree: usize, node: usize) -> String {
    format!("tree{tree}_split{node}")
}

/// An exact `f64` constant.
fn literal(value: f64) -> String {
    format!("f64::from_bits({:#018x})", value.to_bits())
}

/// Parse `N <model.txt>` after `--block-trees` and call [`generate_with_blocks`].
/// Report invalid arguments or model errors before writing any output.
fn block_source(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<String, Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: static_trees --block-trees <N> <model.txt>";
    let (Some(size), Some(path), None) = (args.next(), args.next(), args.next()) else {
        return Err(USAGE.into());
    };
    let size = size
        .to_str()
        .and_then(|size| size.parse::<usize>().ok())
        .filter(|&size| size > 0)
        .ok_or_else(|| {
            format!(
                "--block-trees expects a positive integer up to {}",
                usize::MAX
            )
        })?;
    let text = std::fs::read_to_string(&path)?;
    Ok(generate_with_blocks(&text, size)?)
}

/// Parse the mode and model path following `--pool` and call [`generate_with_pool`].
fn pool_source(
    _args: impl Iterator<Item = std::ffi::OsString>,
) -> Result<String, Box<dyn std::error::Error>> {
    todo!("parse --pool leaves|thresholds|all <model.txt>")
}

/// Read one model path and write generated source to stdout.
#[cfg_attr(test, allow(dead_code))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next();
    if path.as_deref() == Some(std::ffi::OsStr::new("--pool")) {
        print!("{}", pool_source(args)?);
        return Ok(());
    }
    if path.as_deref() == Some(std::ffi::OsStr::new("--block-trees")) {
        print!("{}", block_source(args)?);
        return Ok(());
    }
    let (Some(path), None) = (path, args.next()) else {
        return Err("usage: static_trees [--block-trees <N>] <model.txt>".into());
    };
    let text = std::fs::read_to_string(&path)?;
    print!("{}", generate(&text)?);
    Ok(())
}
