//! Exercise the full stack-buffer boundary without relying on a test-only limit.
#[path = "support/allocations.rs"]
mod allocations;

use spinney::{Error, Predictor, Scorer};
use std::fmt::Write;

fn array(text: &mut String, name: &str, values: impl Iterator<Item = i32>) {
    write!(text, "{name}=").unwrap();
    for value in values {
        write!(text, "{value} ").unwrap();
    }
    text.push('\n');
}

#[test]
fn deeply_nested_tree_spans_two_buffers_and_preserves_neighbors() {
    // A chain of right children maps each integer x to leaf x. The last
    // leaf lies in the second slice. Constant trees bracket the chain.
    let depth = 65_536;
    let mut text = String::from(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\n\
         objective=regression\nfeature_names=x\n\n\
         Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value=0.25\n\n\
         Tree=1\nnum_leaves=65537\nnum_cat=0\n",
    );
    array(&mut text, "split_feature", (0..depth).map(|_| 0));
    array(&mut text, "threshold", 0..depth);
    array(&mut text, "decision_type", (0..depth).map(|_| 2));
    array(&mut text, "left_child", (0..depth).map(|i| !i));
    array(&mut text, "right_child", (1..depth).chain([!depth]));
    array(&mut text, "leaf_value", 0..=depth);
    text.push_str("\nTree=2\nnum_leaves=1\nnum_cat=0\nleaf_value=0.5\n\nend of trees\n");

    let scorer: Scorer = text.parse().unwrap();
    for x in [depth, 0, depth - 1, 1, depth] {
        let row = [f64::from(x)];
        let before = allocations::count();
        assert_eq!(scorer.predict_raw(&row).unwrap(), row[0] + 0.75);
        assert_eq!(scorer.predict(&row).unwrap(), row[0] + 0.75);
        assert_eq!(allocations::count(), before);
    }
    for row in [&[][..], &[1.0, 2.0][..]] {
        assert!(matches!(
            scorer.predict_raw(row),
            Err(Error::RowWidthMismatch { expected: 1, .. })
        ));
        assert!(matches!(
            scorer.predict(row),
            Err(Error::RowWidthMismatch { expected: 1, .. })
        ));
    }
}

#[test]
fn resets_each_nonempty_block_before_evaluating_the_next_tree() {
    let mut text = String::from(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\n\
         objective=regression\nfeature_names=x\n\n",
    );
    // The first 1024 two-leaf trees fill a block. At x=1 they clear bit 0.
    // The last tree needs that bit set again to select its left leaf.
    for tree in 0..=1024 {
        let threshold = if tree == 1024 { 1 } else { 0 };
        writeln!(
            text,
            "Tree={tree}\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\n\
            threshold={threshold}\ndecision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=0 1\n"
        )
        .unwrap();
    }
    text.push_str("end of trees\n");
    let scorer: Scorer = text.parse().unwrap();
    for (x, expected) in [(1., 1024.), (0., 0.), (2., 1025.), (1., 1024.)] {
        let before = allocations::count();
        assert_eq!(scorer.predict_raw(&[x]).unwrap(), expected);
        assert_eq!(allocations::count(), before);
    }
}

#[test]
fn applies_split_masks_inside_the_second_slice() {
    let depth = 65_600;
    let mut text = format!(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\n\
         objective=regression\nfeature_names=x\n\nTree=0\nnum_leaves={}\nnum_cat=0\n",
        depth + 1
    );
    array(&mut text, "split_feature", (0..depth).map(|_| 0));
    array(&mut text, "threshold", 0..depth);
    array(&mut text, "decision_type", (0..depth).map(|_| 2));
    array(&mut text, "left_child", (0..depth).map(|i| !i));
    array(&mut text, "right_child", (1..depth).chain([!depth]));
    array(&mut text, "leaf_value", 0..=depth);
    text.push_str("\nend of trees\n");
    let scorer: Scorer = text.parse().unwrap();
    for x in [65_535., 65_536., 65_537., 65_599., 65_600.] {
        assert_eq!(scorer.predict_raw(&[x]).unwrap(), x);
    }
}

#[test]
fn clips_a_left_subtree_mask_across_two_slices() {
    // The root's left child is a rightward chain of 65,537 leaves.
    // Going right at the root must also clear bit zero of the second slice.
    let boundary = 65_536;
    let mut text = String::from(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\n\
         objective=regression\nfeature_names=x\n\nTree=0\nnum_leaves=65538\nnum_cat=0\n",
    );
    array(&mut text, "split_feature", (0..=boundary).map(|_| 0));
    array(
        &mut text,
        "threshold",
        [boundary].into_iter().chain(0..boundary),
    );
    array(&mut text, "decision_type", (0..=boundary).map(|_| 2));
    array(
        &mut text,
        "left_child",
        [1].into_iter().chain((0..boundary).map(|i| !i)),
    );
    array(
        &mut text,
        "right_child",
        [!(boundary + 1)]
            .into_iter()
            .chain(2..=boundary)
            .chain([!boundary]),
    );
    array(&mut text, "leaf_value", 0..=boundary + 1);
    text.push_str("\nend of trees\n");
    let scorer: Scorer = text.parse().unwrap();
    for x in [0., 65_535., 65_536., 65_537.] {
        assert_eq!(scorer.predict_raw(&[x]).unwrap(), x);
    }
}
