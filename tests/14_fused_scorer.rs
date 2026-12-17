//! Compare numerical routing and tree-order sums with the direct tree walk.
#[path = "support/allocations.rs"]
mod allocations;

use spinney::{Naive, Predictor, Scorer};
use std::fmt::Write;

fn check(trees: &[String], rows: impl IntoIterator<Item = [f64; 2]>) {
    let mut text = String::from(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=1\n\
         objective=regression\nfeature_names=x y\n\n",
    );
    for (i, tree) in trees.iter().enumerate() {
        writeln!(text, "Tree={i}\n{tree}\n").unwrap();
    }
    text.push_str("end of trees\n");
    let naive: Naive = text.parse().unwrap();
    let scorer: Scorer = text.parse().unwrap();
    for row in rows {
        let expected = naive.predict_raw(&row).unwrap();
        let before = allocations::count();
        let actual = scorer.predict_raw(&row).unwrap();
        assert_eq!(allocations::count(), before, "allocation for {row:?}");
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{row:?}: {actual} vs {expected}"
        );
    }
}

fn stump(threshold: f64, decision: u8, left: f64, right: f64) -> String {
    format!(
        "num_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold={threshold}\n\
         decision_type={decision}\nleft_child=-1\nright_child=-2\nleaf_value={left} {right}"
    )
}

#[test]
fn equality_and_neighbors_on_both_sides_of_signed_pivots() {
    for pivot in [-2.0_f64, 2.0] {
        let mut trees = Vec::new();
        let mut rows = Vec::new();
        for delta in -4..=4 {
            let t = pivot + f64::from(delta) / 4.0;
            trees.push(stump(t, 2, 0.0, 1.0));
            for bits in [t.to_bits() - 1, t.to_bits(), t.to_bits() + 1] {
                rows.push([f64::from_bits(bits), 0.0]);
            }
        }
        check(&trees, rows);
    }
}

#[test]
fn signed_zero_cutoff_and_nan_distinguish_every_default_and_missing_mode() {
    let z = f64::from(1e-35_f32);
    let outside = f64::from_bits(z.to_bits() + 1);
    let inside = f64::from_bits(z.to_bits() - 1);
    let mut trees = Vec::new();
    // Each right branch sets a distinct bit in the exact integer score.
    for t in [-outside, -z, -0.0, 0.0, z, outside] {
        for decision in [0, 2, 4, 6, 8, 10] {
            trees.push(stump(t, decision, 0.0, (1_u64 << trees.len()) as f64));
        }
    }
    let values = [
        -outside,
        -z,
        -inside,
        -0.0,
        0.0,
        inside,
        z,
        outside,
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
    ];
    check(&trees, values.map(|x| [x, 0.0]));
}

fn field(values: impl Iterator<Item = i32>) -> String {
    values.map(|v| v.to_string()).collect::<Vec<_>>().join(" ")
}

/// Split consecutive leaf intervals in half. Optionally use the same y
/// threshold at multiple nodes, with independent missing directions.
fn balanced(leaves: i32, repeat: bool) -> String {
    struct Node {
        feature: i32,
        threshold: i32,
        decision: i32,
        left: i32,
        right: i32,
    }

    fn build(nodes: &mut Vec<Node>, lo: i32, hi: i32, repeat: bool) -> i32 {
        if hi - lo == 1 {
            return !lo;
        }
        let mid = (lo + hi) / 2;
        let index = nodes.len();
        let use_y = repeat && (hi - lo <= 3 || (32..=96).contains(&(hi - lo)));
        nodes.push(Node {
            feature: i32::from(use_y),
            threshold: if use_y { -3 } else { mid - 1 },
            decision: [0, 2, 4, 6, 8, 10][index % 6],
            left: 0,
            right: 0,
        });
        nodes[index].left = build(nodes, lo, mid, repeat);
        nodes[index].right = build(nodes, mid, hi, repeat);
        index as i32
    }

    let mut nodes = Vec::new();
    build(&mut nodes, 0, leaves, repeat);
    format!(
        "num_leaves={leaves}\nnum_cat=0\nsplit_feature={}\nthreshold={}\n\
         decision_type={}\nleft_child={}\nright_child={}\nleaf_value={}",
        field(nodes.iter().map(|n| n.feature)),
        field(nodes.iter().map(|n| n.threshold)),
        field(nodes.iter().map(|n| n.decision)),
        field(nodes.iter().map(|n| n.left)),
        field(nodes.iter().map(|n| n.right)),
        field(0..leaves),
    )
}

#[test]
fn repeated_thresholds_across_partial_and_full_words() {
    let trees = [63, 64, 65, 127, 128, 129, 192, 193, 255, 256].map(|n| balanced(n, true));
    check(
        &trees,
        (-1..=256)
            .map(f64::from)
            .chain([f64::NAN])
            .flat_map(|x| [-4.0, -3.0, -2.0, 0.0, f64::NAN].map(move |y| [x, y])),
    );
}

#[test]
fn mixed_tree_sizes_across_the_four_word_boundary() {
    let trees = [65, 256, 257, 31, 513, 129].map(|n| balanced(n, false));
    check(&trees, (-1..=513).map(|x| [f64::from(x), 0.0]));
}

#[test]
fn cancellation_keeps_file_order_across_a_full_block() {
    // 1020 one-word trees plus a four-word tree fill the first block.
    // Summing the second block separately would lose the small final terms.
    let mut trees = vec![stump(-1.0, 2, 0.0, 1.0); 1019];
    trees.push(stump(1.0, 2, 1e30, 0.0));
    trees.push(balanced(256, false));
    trees.push(stump(1.0, 2, -1e30, 0.0));
    trees.push("num_leaves=1\nnum_cat=0\nleaf_value=0.25".into());
    trees.push(balanced(193, true));
    check(
        &trees,
        [[1.0, -3.0], [255.0, 1.0], [-2.0, 0.0], [64.0, f64::NAN]],
    );
}
