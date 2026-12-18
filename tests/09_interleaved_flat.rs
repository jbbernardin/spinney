mod common;

use common::{model, tree};
use spinney::{Error, Flat, Naive, Predictor};

fn check(objective: &str, trees: &[String], rows: &[[f64; 2]]) {
    let text = model(objective, trees);
    let naive: Naive = text.parse().unwrap();
    let flat: Flat = text.parse().unwrap();
    for row in rows {
        let expected = naive.predict_raw(row).unwrap();
        assert_eq!(
            flat.predict_raw(row).unwrap().to_bits(),
            expected.to_bits(),
            "{} trees, row {row:?}, expected {expected}",
            trees.len()
        );
        let output = naive.predict(row).unwrap();
        let actual = flat.predict(row).unwrap();
        assert!(
            (actual - output).abs() <= 1e-12 * output.abs(),
            "{} trees, row {row:?}, expected {output}, got {actual}",
            trees.len()
        );
    }
}

fn constant(value: &str) -> String {
    tree("", "", "", "", "", value)
}

// Each split can terminate immediately. Large positive inputs reach the last leaf.
fn chain(depth: usize, index: usize) -> String {
    let column = |values: Vec<usize>| {
        values
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    };
    let features = column((0..depth).map(|i| (index + i) % 2).collect());
    let thresholds = column((1..=depth).collect());
    let modes = column((0..depth).map(|i| [0, 8, 10][(index + i) % 3]).collect());
    let left = (1..=depth)
        .map(|i| format!("-{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let right = format!("{} -{}", column((1..depth).collect()), depth + 1);
    let leaves = column((0..=depth).map(|i| (index + 1) * (i + 1)).collect());
    tree(&features, &thresholds, &modes, &left, &right, &leaves)
}

#[test]
fn uneven_depths_and_early_exits_across_full_groups_and_tails() {
    let rows = [
        [f64::INFINITY; 2],
        [f64::NEG_INFINITY; 2],
        [1.0, 8.0],
        [f64::from_bits(1.0_f64.to_bits() + 1), 4.0],
        [7.0, 2.0],
        [f64::NAN, 20.0],
        [20.0, f64::NAN],
        [f64::NAN; 2],
        [13.0, 15.0],
    ];
    let mut trees = Vec::new();
    for i in 0..=32 {
        trees.push(chain([14, 1, 6, 3, 11, 2, 5, 9][i % 8], i));
        check("regression", &trees, &rows);
    }
}

#[test]
fn constant_roots_and_nonadjacent_children_can_share_a_group() {
    let mut trees: Vec<_> = (0..19)
        .map(|i| match i % 5 {
            0 | 3 => constant("-0.25"),
            1 => tree(
                "1 0 0 1",
                "1 -2 3 -1",
                "2 2 0 8",
                "2 -2 3 -1",
                "1 -3 -4 -5",
                "11 22 33 44 55",
            ),
            _ => chain(i + 1, i),
        })
        .collect();
    let rows = [
        [3.0, 1.0],
        [-2.0, 2.0],
        [4.0, -1.0],
        [f64::NAN; 2],
        [25.0; 2],
    ];
    for _ in 0..8 {
        check("regression", &trees, &rows);
        trees.rotate_left(1);
    }
}

#[test]
fn zero_checks_at_roots_and_below_them_respect_each_missing_mode() {
    let edge = f64::from(1e-35_f32);
    let outside = f64::from_bits(edge.to_bits() + 1);
    let mut rows = Vec::new();
    for x in [
        0.0,
        -0.0,
        edge,
        -edge,
        outside,
        -outside,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        rows.extend([[x, -1.0], [x, 2.0], [x, f64::NAN]]);
    }
    let mut trees = vec![tree("1", "-1", "0", "-1", "-2", "-0.25 0.25"); 17];
    for (i, mode) in ["0", "2", "4", "6", "8", "10"].iter().enumerate() {
        let threshold = if i % 2 == 0 { "0" } else { "-1e-40" };
        trees[2 * i] = tree("0", threshold, mode, "-1", "-2", "-0.5 0.5");
        trees[2 * i + 1] = tree(
            "1 0",
            &format!("1 {threshold}"),
            &format!("10 {mode}"),
            "1 -2",
            "-1 -3",
            "0 -1 1",
        );
        check("binary sigmoid:1.5", &trees, &rows);
    }
    trees.rotate_right(5);
    check("binary sigmoid:1.5", &trees, &rows);
}

#[test]
fn cancellation_preserves_file_order_across_group_boundaries() {
    for start in 0..=16 {
        let mut trees = vec![tree("1", "1", "8", "-1", "-2", "0 2"); start];
        trees.extend([
            tree("0", "-1", "0", "-1", "-2", "3 18014398509481984"),
            constant("1"),
            tree("1", "1", "10", "-1", "-2", "-18014398509481984 7"),
            constant("0.5"),
        ]);
        trees.resize(20, tree("0", "-1", "0", "-1", "-2", "9 0"));
        check(
            "regression",
            &trees,
            &[[0.0; 2], [f64::NAN; 2], [-2.0, 3.0]],
        );
    }
}

#[test]
fn width_is_checked_before_traversal_even_for_unused_columns() {
    let trees = vec![tree("0", "1", "0", "-1", "-2", "1 2"); 17];
    let flat: Flat = model("binary sigmoid:1", &trees).parse().unwrap();
    for row in [&[][..], &[1.0], &[1.0, 2.0, 3.0]] {
        for result in [flat.predict_raw(row), flat.predict(row)] {
            assert!(
                matches!(result, Err(Error::RowWidthMismatch { expected: 2, actual }) if actual == row.len())
            );
        }
    }
}
