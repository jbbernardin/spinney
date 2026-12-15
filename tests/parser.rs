//! Standalone grammar cases based on LightGBM v4.6.0 SaveModelToString,
//! Tree::ToString and tree.h. No training data or prediction oracle is needed.

use spinney::{Child, MissingType, Model, Objective, ParseError, Split};
use std::str::FromStr;

const HEADER: &str = "tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=2
objective=regression
feature_names=price count unused
feature_infos=[0:5] [-1:1] none
";

const BRANCHES: &str = "num_leaves=4
num_cat=0
split_feature=1 0 1
split_gain=3 2 1
threshold=1.0000000000000002 2.5 -1e-35
decision_type=2 4 10
left_child=1 -1 -2
right_child=2 -3 -4
leaf_value=-0.25 1.0000000000000002 3e-10 -4
leaf_weight=1 1 1 1
leaf_count=1 1 1 1
internal_value=0 0 0
internal_weight=4 2 2
internal_count=4 2 2
is_linear=0
shrinkage=0.1

";

const CONSTANT: &str = "num_leaves=1
num_cat=0
split_feature=
split_gain=
threshold=
decision_type=
left_child=
right_child=
leaf_value=7.125
leaf_weight=
leaf_count=4
internal_value=
internal_weight=
internal_count=
is_linear=0
shrinkage=1

";

fn document(header: &str, trees: &[&str]) -> String {
    let blocks: Vec<_> = trees
        .iter()
        .enumerate()
        .map(|(i, body)| format!("Tree={i}\n{body}"))
        .collect();
    let sizes = blocks
        .iter()
        .map(|s| s.len().to_string())
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "{header}tree_sizes={sizes}\n\n{}end of trees\n",
        blocks.concat()
    )
}

#[test]
fn preserves_header_tree_order_and_constant_contribution() {
    let mut text = document(HEADER, &[BRANCHES, CONSTANT]);
    text.push_str("\nfeature_importances:\ncount=2\nprice=1\n\nparameters:\n[objective: regression]\nend of parameters\n\npandas_categorical:null\n");
    let model = Model::from_str(&text).unwrap();
    assert_eq!(model.feature_names, ["price", "count", "unused"]);
    assert_eq!(model.objective, Objective::Regression);
    assert_eq!(model.trees.len(), 2);
    assert_eq!(model.trees[0].shrinkage, 0.1);
    assert_eq!(
        model.trees[0].leaf_values,
        [-0.25, 1.0000000000000002, 3e-10, -4.0]
    );
    assert!(model.trees[1].splits.is_empty());
    assert_eq!(model.trees[1].leaf_values, [7.125]);
    assert_eq!(model.trees[1].shrinkage, 1.0);
}

#[test]
fn decodes_children_and_missing_bits_independently() {
    let model = Model::from_str(&document(HEADER, &[BRANCHES])).unwrap();
    assert_eq!(
        model.trees[0].splits,
        [
            Split {
                feature: 1,
                threshold: 1.0000000000000002,
                missing: MissingType::None,
                default_left: true,
                left: Child::Split(1),
                right: Child::Split(2)
            },
            Split {
                feature: 0,
                threshold: 2.5,
                missing: MissingType::Zero,
                default_left: false,
                left: Child::Leaf(0),
                right: Child::Leaf(2)
            },
            Split {
                feature: 1,
                threshold: -1e-35,
                missing: MissingType::NaN,
                default_left: true,
                left: Child::Leaf(1),
                right: Child::Leaf(3)
            },
        ]
    );
}

#[test]
fn retains_binary_sigmoid_scale() {
    let header = HEADER.replace("regression", "binary sigmoid:2.75");
    let model = Model::from_str(&document(&header, &[CONSTANT])).unwrap();
    assert_eq!(model.objective, Objective::Binary { sigmoid: 2.75 });
}

#[test]
fn accepts_more_than_255_leaves() {
    let n = 256;
    let column = |values: Vec<i32>| {
        values
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    };
    let zeros = column(vec![0; n]);
    let leaves = column((0..=n as i32).collect());
    let left = column((-256..0).rev().collect());
    let right = column((1..256).chain([-257]).collect());
    let body = format!(
        "num_leaves=257
num_cat=0
split_feature={zeros}
threshold={zeros}
decision_type={zeros}
left_child={left}
right_child={right}
leaf_value={leaves}
is_linear=0
shrinkage=1

"
    );
    let model = Model::from_str(&document(HEADER, &[&body])).unwrap();
    assert_eq!(model.trees[0].splits.len(), 256);
    assert_eq!(model.trees[0].splits[255].right, Child::Leaf(256));
    assert_eq!(model.trees[0].leaf_values.len(), 257);
    assert_eq!(model.trees[0].leaf_values[256], 256.0);
}

fn diagnostic(error: ParseError, terms: &[&str]) {
    let message = error.to_string().to_lowercase();
    assert!(
        terms.iter().any(|term| message.contains(term)),
        "expected a diagnostic mentioning one of {terms:?}, got {message:?}"
    );
}

fn unsupported(text: &str, terms: &[&str]) {
    let error = Model::from_str(text).unwrap_err();
    assert!(matches!(error, ParseError::Unsupported(_)), "{error:?}");
    diagnostic(error, terms);
}

fn invalid(text: &str, terms: &[&str]) {
    let error = Model::from_str(text).unwrap_err();
    assert!(matches!(error, ParseError::Invalid(_)), "{error:?}");
    diagnostic(error, terms);
}

#[test]
fn rejects_unsupported_objectives_and_output_modes() {
    for (old, new, terms) in [
        (
            "regression",
            "multiclass num_class:3",
            &["multiclass", "objective"][..],
        ),
        ("regression", "lambdarank", &["rank", "objective"]),
        ("regression", "none", &["custom", "objective"]),
        ("regression", "custom", &["custom", "objective"]),
        ("regression", "poisson", &["poisson", "objective"]),
        (
            "regression",
            "regression sqrt",
            &["sqrt", "objective", "transform"],
        ),
        ("num_class=1", "num_class=3", &["class"]),
        (
            "num_tree_per_iteration=1",
            "num_tree_per_iteration=2",
            &["iteration", "multi"],
        ),
        (
            "objective=regression",
            "objective=regression\naverage_output",
            &["averag", "random forest"],
        ),
    ] {
        unsupported(&document(&HEADER.replace(old, new), &[BRANCHES]), terms);
    }
}

#[test]
fn absent_objective_cannot_silently_become_regression() {
    let header = HEADER.replace("objective=regression\n", "");
    diagnostic(
        Model::from_str(&document(&header, &[CONSTANT])).unwrap_err(),
        &["objective", "custom"],
    );
}

#[test]
fn rejects_invalid_binary_scales() {
    for scale in ["0", "-1", "NaN", "inf", "abc"] {
        let header = HEADER.replace("regression", &format!("binary sigmoid:{scale}"));
        invalid(&document(&header, &[CONSTANT]), &["sigmoid", "objective"]);
    }
}

#[test]
fn checks_later_trees_for_categorical_and_linear_features() {
    for (old, new, terms) in [
        ("num_cat=0", "num_cat=1", &["cat"][..]),
        ("decision_type=2 4 10", "decision_type=2 5 10", &["cat"]),
        ("is_linear=0", "is_linear=1", &["linear"]),
    ] {
        unsupported(
            &document(HEADER, &[CONSTANT, &BRANCHES.replace(old, new)]),
            terms,
        );
    }
}

#[test]
fn rejects_foreign_formats_and_empty_input() {
    for text in [
        "",
        r#"{"learner":{},"version":[2,0,0]}"#,
        r#"{"oblivious_trees":[],"model_info":{}}"#,
        "CBM1",
    ] {
        diagnostic(
            Model::from_str(text).unwrap_err(),
            &[
                "lightgbm", "format", "header", "empty", "tree", "xgboost", "catboost",
            ],
        );
    }
}

#[test]
fn validates_feature_metadata() {
    for header in [
        HEADER.replace(" unused", ""),
        HEADER.replace("max_feature_idx=2", "max_feature_idx=x"),
    ] {
        invalid(&document(&header, &[BRANCHES]), &["feature"]);
    }
}

#[test]
fn rejects_bad_array_lengths_numbers_and_decision_codes() {
    for (old, new, term) in [
        ("num_leaves=4", "num_leaves=0", "leav"),
        ("split_feature=1 0 1", "split_feature=1 0 3", "feature"),
        ("split_feature=1 0 1", "split_feature=1 0", "feature"),
        ("threshold=1.0000000000000002 2.5 -1e-35\n", "", "threshold"),
        ("2.5 -1e-35", "bad -1e-35", "threshold"),
        ("2.5 -1e-35", "2.5 -1e-35 4", "threshold"),
        ("decision_type=2 4 10", "decision_type=2 4", "decision"),
        ("decision_type=2 4 10", "decision_type=2 12 10", "decision"),
        ("left_child=1 -1 -2", "left_child=1 -1", "child"),
        ("right_child=2 -3 -4", "right_child=2 -3", "child"),
        ("3e-10 -4", "3e-10", "leaf"),
        ("3e-10 -4", "3e-10 bad", "leaf"),
        ("shrinkage=0.1", "shrinkage=bad", "shrinkage"),
    ] {
        invalid(&document(HEADER, &[&BRANCHES.replace(old, new)]), &[term]);
    }
}

#[test]
fn rejects_dangling_children_cycles_and_shared_nodes() {
    for children in [
        "3 -1 -2", "1 -1 -5", "0 -1 -2", "1 1 -2", "2 -1 -2", "1 -1 -1",
    ] {
        let body = BRANCHES.replace("left_child=1 -1 -2", &format!("left_child={children}"));
        invalid(
            &document(HEADER, &[&body]),
            &[
                "child",
                "index",
                "cycle",
                "root",
                "node",
                "leaf",
                "parent",
                "reachable",
                "tree",
            ],
        );
    }
}
