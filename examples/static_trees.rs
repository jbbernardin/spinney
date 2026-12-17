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
//! normalization is computed once per feature, and only for features with a
//! split whose threshold lies in `[-kZeroThreshold, kZeroThreshold)`, the only
//! range where it can change the outcome. Zero-as-missing splits share one
//! hoisted `|x| > kZeroThreshold` predicate per feature.
//!
//! Paths deeper than 32 splits continue in helper functions, so the compiler
//! never sees deeply nested expressions. `predict_raw` computes every derived
//! feature value once and passes the ones helpers read in a `Features` struct,
//! so no normalization repeats within a prediction. Only numbers produced by the
//! generator are emitted, never feature names or other model text.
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

/// Parse model text with `spinney::Model` and emit safe, self-contained Rust.
///
/// The generated `pub fn predict_raw(row: &[f64]) -> Option<f64>` sums trees
/// in file order. `pub fn predict(row: &[f64]) -> Option<f64>` also applies the
/// objective. Both return `None` unless the row includes every training column
/// and no extra columns. Invalid or unsupported models return a diagnostic.
pub fn generate(text: &str) -> Result<String, String> {
    let model: Model = text
        .parse()
        .map_err(|e: spinney::ParseError| e.to_string())?;
    let width = model.feature_names.len();
    let mut generator = Generator {
        model: &model,
        pending: Vec::new(),
        uses_zero: false,
    };

    // The entry point inlines the top of every tree.
    let mut body = Body::default();
    body.code.push_str("    let sum = 0.0_f64;\n");
    for (index, tree) in model.trees.iter().enumerate() {
        body.code.push_str("    let sum = sum + ");
        if tree.splits.is_empty() {
            body.code.push_str(&literal(tree.leaf_values[0]));
        } else {
            generator.subtree(&mut body, index, &Child::Split(0), 0, 1);
        }
        body.code.push_str(";\n");
    }
    body.code.push_str("    Some(sum)\n");

    // Helpers continue subtrees that were cut off at the depth limit.
    let mut helper_bodies = Vec::new();
    while let Some((tree, node)) = generator.pending.pop() {
        let mut helper = Body::default();
        helper.code.push_str("    ");
        generator.subtree(&mut helper, tree, &Child::Split(node), 0, 1);
        helper.code.push('\n');
        helper_bodies.push((helper_name(tree, node), helper));
    }

    // Helpers read derived values computed once in `predict_raw`, passed in
    // a `Features` struct, so normalization never repeats within a prediction.
    let mut shared: BTreeMap<usize, Uses> = BTreeMap::new();
    for (_, helper) in &helper_bodies {
        for (&f, &uses) in &helper.used {
            shared.entry(f).or_default().merge(uses);
        }
    }
    let mut computed = body.used.clone();
    for (&f, &uses) in &shared {
        computed.entry(f).or_default().merge(uses);
    }

    let mut entry = if computed.is_empty() {
        format!("    if row.len() != {width} {{\n        return None;\n    }}\n")
    } else {
        format!("    let row = <&[f64; {width}]>::try_from(row).ok()?;\n")
    };
    entry += &prelude(&computed);
    let mut features = String::new();
    if !helper_bodies.is_empty() {
        let fields = names(&shared);
        writeln!(
            entry,
            "    let features = &Features {{ {} }};",
            fields.join(", ")
        )
        .unwrap();
        features.push_str(
            "\n/// Feature values shared with the helper functions.\nstruct Features {\n",
        );
        for name in &fields {
            let ty = if name.starts_with('p') { "bool" } else { "f64" };
            writeln!(features, "    {name}: {ty},").unwrap();
        }
        features.push_str("}\n");
    }
    entry += &body.code;

    let mut helpers = String::new();
    for (name, helper) in &helper_bodies {
        write!(
            helpers,
            "\nfn {name}(features: &Features) -> f64 {{\n    let Features {{ {}, .. }} = *features;\n{}}}\n",
            names(&helper.used).join(", "),
            helper.code
        )
        .unwrap();
    }

    let transform = match model.objective {
        Objective::Regression => "    Some(raw)\n".to_string(),
        Objective::Binary { sigmoid } => format!(
            "    let sigmoid = {};\n    Some(1.0 / (1.0 + (-sigmoid * raw).exp()))\n",
            literal(sigmoid)
        ),
    };
    let zero = if generator.uses_zero {
        format!(
            "\n/// LightGBM's `kZeroThreshold`.\nconst ZERO: f64 = {};\n",
            literal(ZERO_THRESHOLD)
        )
    } else {
        String::new()
    };

    Ok(format!(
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
{helpers}",
        trees = model.trees.len(),
    ))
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

impl Generator<'_> {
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

/// Read one model path and write generated source to stdout.
#[cfg_attr(test, allow(dead_code))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let (Some(path), None) = (args.next(), args.next()) else {
        return Err("usage: static_trees <model.txt>".into());
    };
    let text = std::fs::read_to_string(&path)?;
    print!("{}", generate(&text)?);
    Ok(())
}

/// Runs inside `tests/16_static_trees.rs`, which includes this file as a module.
#[cfg(test)]
mod tests {
    use crate::{check, common::model, common::tree};

    /// Zero-as-missing splits past the inline depth must still bind `x{f}`.
    #[test]
    fn deep_zero_as_missing_chain_compiles() {
        let n: i32 = 40;
        let join = |v: Vec<String>| v.join(" ");
        let text = model(
            "regression",
            &[tree(
                &join((0..n).map(|_| "0".into()).collect()),
                &join((0..n).map(|i| (i - 20).to_string()).collect()),
                &join(
                    (0..n)
                        .map(|i| if i % 2 == 0 { "6" } else { "4" }.into())
                        .collect(),
                ),
                &join((1..=n).map(|i| format!("-{i}")).collect()),
                &join(
                    (1..n)
                        .map(|i| i.to_string())
                        .chain([format!("-{}", n + 1)])
                        .collect(),
                ),
                &join((0..=n).map(|i| i.to_string()).collect()),
            )],
        );
        let rows: Vec<Vec<f64>> = [
            f64::NAN,
            -0.0,
            1e-36,
            11.5,
            12.0,
            13.0,
            18.5,
            25.0,
            f64::INFINITY,
        ]
        .map(|x| vec![x, 0.0])
        .into();
        let reference = text.parse::<spinney::Naive>().unwrap();
        check(super::generate(&text).unwrap(), &reference, &rows);
    }
}
