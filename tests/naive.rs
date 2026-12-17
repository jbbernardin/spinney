//! Standalone numerical contracts for the baseline predictor.

use spinney::{Error, Naive, Predictor};
use std::str::FromStr;

// Each case uses two features, including models that split on only one.
fn model(objective: &str, trees: &[String]) -> String {
    let mut text = format!(
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n\
         max_feature_idx=1\nobjective={objective}\nfeature_names=x y\n\
         feature_infos=[-512:512] [-512:512]\n\n"
    );
    for (index, tree) in trees.iter().enumerate() {
        text.push_str(&format!("Tree={index}\n{tree}\n\n"));
    }
    text.push_str("end of trees\n");
    text
}

fn tree(
    features: &str,
    thresholds: &str,
    decisions: &str,
    left: &str,
    right: &str,
    leaves: &str,
) -> String {
    let count = leaves.split_whitespace().count();
    format!(
        "num_leaves={count}\nnum_cat=0\nsplit_feature={features}\nthreshold={thresholds}\n\
         decision_type={decisions}\nleft_child={left}\nright_child={right}\n\
         leaf_value={leaves}\nis_linear=0\nshrinkage=0.25\n"
    )
}

fn constant(value: &str) -> String {
    tree("", "", "", "", "", value)
}

fn check(text: &str, cases: &[([f64; 2], f64, f64)]) {
    let model = Naive::from_str(text).expect("valid numerical model");
    let predictor: &dyn Predictor = &model;
    for &(row, raw, output) in cases {
        let score: Result<f64, Error> = predictor.predict_raw(&row);
        assert_eq!(
            score.unwrap().to_bits(),
            raw.to_bits(),
            "raw score for {row:?}"
        );
        let prediction: Result<f64, Error> = predictor.predict(&row);
        let actual = prediction.unwrap();
        assert!(
            (actual - output).abs() <= 1e-12 * output.abs(),
            "prediction for {row:?}: expected {output}, got {actual}"
        );
    }
}

#[test]
fn constant_tree_needs_no_split() {
    check(
        &model("regression", &[constant("-3.125")]),
        &[
            ([f64::NAN, f64::INFINITY], -3.125, -3.125),
            ([0.0, 0.0], -3.125, -3.125),
        ],
    );
}

#[test]
fn sums_in_file_order_without_reapplying_shrinkage() {
    // Adding the last two terms first would lose the unit contribution.
    let trees = ["18014398509481984", "-18014398509481984", "1"].map(constant);
    check(&model("regression", &trees), &[([0.0, 0.0], 1.0, 1.0)]);
}

#[test]
fn follows_both_subtrees_and_compares_thresholds_as_f64() {
    let t = tree(
        "1 0 0", "0.5 -2 3", "2 2 2", "2 -4 -2", "1 -1 -3", "4 -7 9 2",
    );
    let above = f64::from_bits(0.5_f64.to_bits() + 1);
    check(
        &model("regression", &[t]),
        &[
            ([3.0, 0.5], -7.0, -7.0),
            ([f64::INFINITY, f64::NEG_INFINITY], 9.0, 9.0),
            ([-2.0, above], 2.0, 2.0),
            ([0.0, f64::INFINITY], 4.0, 4.0),
        ],
    );
}

#[test]
fn missing_modes_obey_each_nodes_default_direction() {
    // Defaults oppose the ordinary comparison with zero in each case.
    for (bits, threshold, missing, zero) in [
        ("0", "1", 5.0, 5.0),
        ("2", "-1", -3.0, -3.0),
        ("4", "1", -3.0, -3.0),
        ("6", "-1", 5.0, 5.0),
        ("8", "1", -3.0, 5.0),
        ("10", "-1", 5.0, -3.0),
    ] {
        let t = tree("0", threshold, bits, "-1", "-2", "5 -3");
        check(
            &model("regression", &[t]),
            &[
                ([f64::NAN, 0.0], missing, missing),
                ([-0.0, 0.0], zero, zero),
                ([0.0, 0.0], zero, zero),
                ([-1e-36, 0.0], zero, zero),
                ([1e-36, 0.0], zero, zero),
                ([-2.0, 0.0], 5.0, 5.0),
                ([2.0, 0.0], -3.0, -3.0),
            ],
        );
    }
}

#[test]
fn zero_missing_has_a_finite_cutoff() {
    let t = tree("0", "1", "4", "-1", "-2", "5 -3");
    let limit = f64::from(1e-35_f32);
    let outside = f64::from_bits(limit.to_bits() + 1);
    check(
        &model("regression", &[t]),
        &[
            ([limit, 0.0], -3.0, -3.0),
            ([-limit, 0.0], -3.0, -3.0),
            ([outside, 0.0], 5.0, 5.0),
            ([-outside, 0.0], 5.0, 5.0),
        ],
    );
}

#[test]
fn binary_applies_configured_sigmoid_once_after_summing() {
    let t = tree("1", "0", "2", "-1", "-2", "-10.5 0.5");
    check(
        &model("binary sigmoid:2", &[constant("0.5"), t]),
        &[
            ([1.0, 0.0], -10.0, 2.0611536181902037e-9),
            ([0.0, 1.0], 1.0, 0.8807970779778823),
        ],
    );
}

#[test]
fn traverses_255_leaves_including_high_indices() {
    // A right spine with one left leaf per split and a final right leaf.
    let series =
        |values: std::ops::Range<i32>| values.map(|v| v.to_string()).collect::<Vec<_>>().join(" ");
    let t = tree(
        &vec!["0"; 254].join(" "),
        &series(0..254),
        &vec!["2"; 254].join(" "),
        &series(-254..0),
        &format!("{} -255", series(1..254)),
        &series(0..255),
    );
    check(
        &model("regression", &[t]),
        &[
            ([0.0, 0.0], 253.0, 253.0),
            ([128.0, 0.0], 125.0, 125.0),
            ([253.0, 0.0], 0.0, 0.0),
            ([254.0, 0.0], 254.0, 254.0),
        ],
    );
}

#[test]
fn both_methods_reject_wrong_row_width_even_for_unused_features() {
    let text = model("regression", &[tree("0", "1", "2", "-1", "-2", "5 -3")]);
    let model = Naive::from_str(&text).unwrap();
    for row in [&[][..], &[1.0], &[1.0, 2.0, 3.0]] {
        assert!(model.predict_raw(row).is_err());
        assert!(model.predict(row).is_err());
    }
}
