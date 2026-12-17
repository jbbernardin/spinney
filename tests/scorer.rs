//! Standalone scoring contracts. The trees below describe integer intervals
//! with known answers and require no generated fixtures or other engines.

#[path = "support/allocations.rs"]
mod allocations;

use spinney::{Error, Predictor, Scorer};
use std::str::FromStr;

struct Split {
    feature: usize,
    threshold: i32,
    decision: u8,
    left: i32,
    right: i32,
}

fn fields<T: ToString>(values: impl IntoIterator<Item = T>) -> String {
    values
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

fn tree(nodes: &[Split], leaves: &[f64]) -> String {
    format!(
        "num_leaves={}
num_cat=0
split_feature={}
split_gain={}
threshold={}
decision_type={}
left_child={}
right_child={}
leaf_value={}
leaf_weight={}
leaf_count={}
internal_value={}
internal_weight={}
internal_count={}
is_linear=0
shrinkage=1

",
        leaves.len(),
        fields(nodes.iter().map(|n| n.feature)),
        fields(vec![1; nodes.len()]),
        fields(nodes.iter().map(|n| n.threshold)),
        fields(nodes.iter().map(|n| n.decision)),
        fields(nodes.iter().map(|n| n.left)),
        fields(nodes.iter().map(|n| n.right)),
        fields(leaves),
        fields(vec![1; leaves.len()]),
        fields(vec![1; leaves.len()]),
        fields(vec![0; nodes.len()]),
        fields(vec![1; nodes.len()]),
        fields(vec![1; nodes.len()]),
    )
}

fn model(objective: &str, trees: &[String]) -> String {
    let blocks: Vec<_> = trees
        .iter()
        .enumerate()
        .map(|(i, t)| format!("Tree={i}\n{t}"))
        .collect();
    format!(
        "tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective={objective}
feature_names=x y
feature_infos=[-1:1024] [-1:1024]
tree_sizes={}

{}end of trees\n",
        fields(blocks.iter().map(String::len)),
        blocks.concat()
    )
}

fn load(text: &str) -> Scorer {
    let loaded: Result<Scorer, Error> = Scorer::from_str(text);
    loaded.expect("supported numerical model")
}

fn check(p: &impl Predictor, row: &[f64], raw: f64, transformed: f64) {
    let before = allocations::count();
    let score: Result<f64, Error> = p.predict_raw(row);
    assert_eq!(
        score.unwrap().to_bits(),
        raw.to_bits(),
        "row {row:?}, expected {raw}"
    );
    let prediction: Result<f64, Error> = p.predict(row);
    let actual = prediction.unwrap();
    assert_eq!(
        allocations::count(),
        before,
        "prediction allocated for {row:?}"
    );
    assert!(
        (actual - transformed).abs() <= 1e-12 * transformed.abs(),
        "row {row:?}, expected {transformed}, got {actual}"
    );
}

// Split [lo, hi) into contiguous ranges. Leaf IDs run in reverse traversal
// order so the position of a set bit cannot be used as the stored leaf ID.
fn interval_nodes(count: i32, feature: usize) -> Vec<Split> {
    fn build(nodes: &mut Vec<Split>, feature: usize, lo: i32, hi: i32, count: i32) -> i32 {
        if hi - lo == 1 {
            return !(count - 1 - lo);
        }
        let mid = (lo + hi) / 2;
        let index = nodes.len();
        nodes.push(Split {
            feature,
            threshold: mid - 1,
            decision: 2,
            left: 0,
            right: 0,
        });
        nodes[index].left = build(nodes, feature, lo, mid, count);
        nodes[index].right = build(nodes, feature, mid, hi, count);
        index as i32
    }
    let mut nodes = Vec::new();
    build(&mut nodes, feature, 0, count, count);
    nodes
}

fn interval_tree(count: i32, feature: usize) -> String {
    let nodes = interval_nodes(count, feature);
    let leaves: Vec<_> = (1..=count).rev().map(f64::from).collect();
    tree(&nodes, &leaves)
}

#[test]
fn every_leaf_across_full_and_partial_words() {
    for count in [63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 513] {
        let scorer = load(&model("regression", &[interval_tree(count, 0)]));
        for x in (0..count).rev() {
            let expected = f64::from(x + 1);
            check(&scorer, &[f64::from(x), 0.0], expected, expected);
        }
        check(&scorer, &[f64::INFINITY, 0.0], count.into(), count.into());
        check(&scorer, &[f64::NEG_INFINITY, 0.0], 1.0, 1.0);
    }
}

#[test]
fn masks_are_independent_across_trees_features_and_calls() {
    let scorer = load(&model(
        "regression",
        &[
            interval_tree(129, 0),
            interval_tree(255, 1),
            interval_tree(65, 0),
        ],
    ));
    for (row, expected) in [
        ([128.0, 254.0], 449.0),
        ([0.0, 0.0], 3.0),
        ([64.0, 128.0], 259.0),
        ([128.0, 0.0], 195.0),
        ([0.0, 254.0], 257.0),
        ([128.0, 254.0], 449.0),
    ] {
        check(&scorer, &row, expected, expected);
    }
}

#[test]
fn constant_trees_and_multiword_scores_accumulate_in_model_order() {
    let scorer = load(&model(
        "regression",
        &[
            tree(&[], &[1e20]),
            interval_tree(255, 1),
            tree(&[], &[-1e20]),
            tree(&[], &[0.125]),
        ],
    ));
    check(&scorer, &[0.0, 254.0], 0.125, 0.125);
}

#[test]
fn binary_uses_the_model_sigmoid_after_summing() {
    let scorer = load(&model(
        "binary sigmoid:2",
        &[interval_tree(257, 1), tree(&[], &[-129.5])],
    ));
    for (x, raw) in [(127.0, -1.5_f64), (128.0, -0.5), (129.0, 0.5)] {
        check(&scorer, &[0.0, x], raw, 1.0 / (1.0 + (-2.0 * raw).exp()));
    }
}

#[test]
fn missing_modes_and_default_directions_on_the_same_feature() {
    // Distinct powers of two encode exactly which trees went right.
    let trees: Vec<_> = [(2, -1), (0, 1), (4, 1), (6, -1), (8, 1), (10, -1)]
        .into_iter()
        .enumerate()
        .map(|(i, (decision, threshold))| {
            tree(
                &[Split {
                    feature: 1,
                    threshold,
                    decision,
                    left: -1,
                    right: -2,
                }],
                &[0.0, f64::from(1 << i)],
            )
        })
        .collect();
    let scorer = load(&model("regression", &trees));
    for (value, expected) in [
        (f64::NAN, 21.0),
        (0.0, 37.0),
        (-0.0, 37.0),
        (1e-40, 37.0),
        (-1e-40, 37.0),
        (1e-20, 41.0),
        (-1.0, 0.0),
        (1.0, 41.0),
        (1.0 + f64::EPSILON, 63.0),
    ] {
        check(&scorer, &[0.0, value], expected, expected);
    }
}

#[test]
fn missing_root_selects_a_subtree_across_the_128_bit_boundary() {
    let mut nodes = interval_nodes(257, 0);
    nodes[0].feature = 1;
    nodes[0].threshold = 0;
    nodes[0].decision = 8; // NaN goes right. Ordinary zero goes left.
    let leaves: Vec<_> = (1..=257).rev().map(f64::from).collect();
    let scorer = load(&model("regression", &[tree(&nodes, &leaves)]));
    for (row, expected) in [
        ([256.0, 0.0], 128.0),
        ([0.0, f64::NAN], 129.0),
        ([256.0, f64::NAN], 257.0),
        ([42.0, -1.0], 43.0),
        ([191.0, 1.0], 192.0),
    ] {
        check(&scorer, &row, expected, expected);
    }
}
