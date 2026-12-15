mod common;

use common::{model, tree};
use spinney::{Error, Flat, Predictor};
use std::str::FromStr;

fn load(objective: &str, trees: &[String]) -> Flat {
    let parsed: Result<Flat, Error> = Flat::from_str(&model(objective, trees));
    parsed.expect("valid numerical model")
}

fn regression(engine: &impl Predictor, row: &[f64], expected: f64) {
    let raw: Result<f64, Error> = engine.predict_raw(row);
    let output: Result<f64, Error> = engine.predict(row);
    assert_eq!(raw.unwrap().to_bits(), expected.to_bits(), "raw {row:?}");
    assert_eq!(
        output.unwrap().to_bits(),
        expected.to_bits(),
        "identity {row:?}"
    );
}

fn constant(value: &str) -> String {
    tree("", "", "", "", "", value)
}

#[test]
fn single_leaf_is_already_scaled() {
    let flat = load("regression", &[constant("-0.12345678901234567")]);
    regression(&flat, &[f64::NAN, f64::INFINITY], -0.12345678901234567);
}

#[test]
fn remaps_nonadjacent_children_and_preserves_threshold_precision() {
    // The left subtree starts at split 2, the right at 1. Split 3 reuses y.
    let flat = load(
        "regression",
        &[tree(
            "1 0 0 1",
            "1.0000000000000002 -2 3 0",
            "2 2 2 2",
            "2 -2 3 -1",
            "1 -3 -4 -5",
            "11 22 33 44 55",
        )],
    );
    let cut = 1.0000000000000002_f64;
    let above = f64::from_bits(cut.to_bits() + 1);
    for (row, value) in [
        ([3.0, cut], 55.0),
        ([-2.0, above], 22.0),
        ([f64::INFINITY, f64::INFINITY], 33.0),
        ([4.0, cut], 44.0),
        ([f64::NEG_INFINITY, 0.0], 11.0),
    ] {
        regression(&flat, &row, value);
    }
}

#[test]
fn missing_modes_and_defaults_are_local_to_each_split() {
    // LightGBM defines kZeroThreshold as a float promoted to double.
    let edge = f64::from(1e-35_f32);
    let outside = f64::from_bits(edge.to_bits() + 1);
    for (bits, threshold, missing, ordinary) in [
        ("0", "1", -1.0, -1.0),
        ("2", "-1", 1.0, 1.0),
        ("4", "1", 1.0, -1.0),
        ("6", "-1", -1.0, 1.0),
        ("8", "1", 1.0, -1.0),
        ("10", "-1", -1.0, 1.0),
    ] {
        let flat = load(
            "regression",
            &[tree("0", threshold, bits, "-1", "-2", "-1 1")],
        );
        regression(&flat, &[f64::NAN, 0.0], missing);
        for x in [0.0, -0.0, edge, -edge] {
            regression(
                &flat,
                &[x, 0.0],
                if matches!(bits, "4" | "6") {
                    missing
                } else {
                    ordinary
                },
            );
        }
        for x in [outside, -outside] {
            regression(&flat, &[x, 0.0], ordinary);
        }
    }
}

#[test]
fn sums_in_file_order_without_regrouping_constant_trees() {
    let flat = load(
        "regression",
        &[
            constant("18014398509481984"),
            tree("0", "0", "2", "-1", "-2", "1 8"),
            constant("-18014398509481984"),
            constant("0.5"),
        ],
    );
    regression(&flat, &[0.0, 0.0], 0.5);
    regression(&flat, &[1.0, 0.0], 8.5);
}

#[test]
fn binary_applies_sigmoid_once_after_summing() {
    let flat = load(
        "binary sigmoid:2.5",
        &[
            tree("1", "0", "8", "-1", "-2", "-7 2"),
            tree("0", "1", "6", "-1", "-2", "1 -2"),
        ],
    );
    for (row, score) in [
        ([0.0, -1.0], -6.0_f64),
        ([2.0, f64::NAN], 0.0),
        ([0.0, 2.0], 3.0),
    ] {
        assert_eq!(flat.predict_raw(&row).unwrap().to_bits(), score.to_bits());
        let expected = 1.0 / (1.0 + (-2.5 * score).exp());
        let actual = flat.predict(&row).unwrap();
        assert!(
            (actual - expected).abs() <= 1e-12 * expected,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn rejects_short_rows_before_traversal() {
    let flat = load("regression", &[tree("1", "0", "2", "-1", "-2", "1 2")]);
    for row in [&[][..], &[0.0]] {
        assert!(flat.predict_raw(row).is_err());
        assert!(flat.predict(row).is_err());
    }
}

#[test]
fn visits_every_leaf_across_index_boundaries() {
    for n in [255, 513] {
        let list = |range: std::ops::Range<usize>| {
            range.map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
        };
        let repeated = |value| vec![value; n - 1].join(" ");
        let left = (1..n)
            .map(|i| format!("-{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let right = format!("{} -{n}", list(1..n - 1));
        let flat = load(
            "regression",
            &[tree(
                &repeated("0"),
                &list(0..n - 1),
                &repeated("2"),
                &left,
                &right,
                &list(1..n + 1),
            )],
        );
        for i in 0..n {
            regression(&flat, &[i as f64, 0.0], (i + 1) as f64);
        }
    }
}
