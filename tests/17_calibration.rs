#[path = "support/allocations.rs"]
mod allocations;
mod common;

use common::{model, tree};
use spinney::{Calibrated, Engine, Error, Naive, Predictor};
use std::{fs, path::Path};

fn check(p: &Calibrated, reference: &Naive, row: &[f64]) {
    let raw = reference.predict_raw(row).unwrap();
    let expected = reference.predict(row).unwrap();
    let before = allocations::count();
    let score = p.predict_raw(row).unwrap();
    let actual = p.predict(row).unwrap();
    assert_eq!(allocations::count(), before, "allocated for {row:?}");
    assert_eq!(score.to_bits(), raw.to_bits(), "raw score for {row:?}");
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs(),
        "prediction for {row:?}: expected {expected}, got {actual}"
    );
}

#[test]
fn independent_calibration_matches_naive_on_all_fixtures() {
    fn shareable<T: Send + Sync + 'static>() {}
    shareable::<Calibrated>();
    for (name, width) in [
        ("binary_basic", 4),
        ("leaves_255", 6),
        ("missing_nan", 4),
        ("missing_zero", 4),
        ("regression_basic", 4),
        ("single_leaf", 3),
    ] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let text = fs::read_to_string(dir.join("model.txt")).unwrap();
        let reference = text.parse::<Naive>().unwrap();
        let p = {
            let a = [0.37, -1.2, 0.81, 0.0, 1.5, -0.3];
            let b = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.1, 1.9];
            Calibrated::new(&text, &[&a[..width], &b[..width]]).unwrap()
        };
        let selected = p.engine();
        assert!(matches!(
            selected,
            Engine::Flat | Engine::Scorer | Engine::Ranked
        ));
        for line in fs::read_to_string(dir.join("inputs.csv")).unwrap().lines() {
            let row: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
            check(&p, &reference, &row);
        }
        assert_eq!(p.engine(), selected);
    }
}

fn one_split() -> String {
    model(
        "binary sigmoid:2.5",
        &[tree("0", "0.5", "10", "-1", "-2", "-0.75 1.25")],
    )
}

#[test]
fn calibrated_predictions_across_rank_capacity() {
    for count in [255, 256] {
        let trees = (1..=count)
            .map(|cut| tree("0", &cut.to_string(), "0", "-1", "-2", "-0.25 0.5"))
            .collect::<Vec<_>>();
        let text = model("regression", &trees);
        let reference = text.parse::<Naive>().unwrap();
        let p = Calibrated::new(&text, &[&[3.5, 1.], &[180.5, -2.]]).unwrap();
        let selected = p.engine();
        for x in [f64::INFINITY, 255., 256., f64::NAN, 1., 255.5] {
            check(&p, &reference, &[x, 0.]);
            assert_eq!(p.engine(), selected);
        }
    }
}

#[test]
fn empty_calibration_defaults_to_flat_and_preserves_binary_transform() {
    let text = one_split();
    let reference = text.parse::<Naive>().unwrap();
    let p = Calibrated::new(&text, &[]).unwrap();
    assert_eq!(p.engine(), Engine::Flat);
    for x in [0.5, f64::INFINITY, f64::NAN, f64::NEG_INFINITY, 0.5] {
        check(&p, &reference, &[x, 0.0]);
    }
}

#[test]
fn empty_ensemble_preserves_objective() {
    for objective in ["regression", "binary sigmoid:1"] {
        let text = format!(
            "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nfeature_names=x\nobjective={objective}\nend of trees\n"
        );
        let reference = text.parse::<Naive>().unwrap();
        let p = Calibrated::new(&text, &[&[0.1]]).unwrap();
        check(&p, &reference, &[1.0]);
    }
}

fn width_error<T>(result: Result<T, Error>, width: usize) {
    assert!(
        matches!(result, Err(Error::RowWidthMismatch { expected: 2, actual }) if actual == width)
    );
}

#[test]
fn validate_even_late_calibration_rows_and_unused_columns() {
    let text = one_split();
    let valid: &[f64] = &[0.2, 3.0];
    let mut rows = vec![valid; 65536];
    for bad in [&[][..], &[0.2], &[0.2, 3.0, 4.0]] {
        rows.push(bad);
        width_error(Calibrated::new(&text, &rows), bad.len());
        rows.pop();
    }
}

#[test]
fn prediction_requires_unused_columns_with_or_without_calibration() {
    let text = one_split();
    let reference = text.parse::<Naive>().unwrap();
    let rows: &[&[f64]] = &[&[0.2, 1.0]];
    for calibration in [rows, &[]] {
        let p = Calibrated::new(&text, calibration).unwrap();
        for bad in [&[][..], &[1.0], &[1.0, 2.0, 3.0]] {
            let before = allocations::count();
            width_error(p.predict_raw(bad), bad.len());
            width_error(p.predict(bad), bad.len());
            assert_eq!(allocations::count(), before);
        }
        check(&p, &reference, &[0.7, f64::NAN]);
    }
}

#[test]
fn propagate_model_errors_even_without_calibration() {
    let rows: &[&[f64]] = &[&[0.1, 0.2]];
    for text in [
        String::new(),
        one_split().replace("threshold=0.5", "threshold=bad"),
        one_split().replace("binary sigmoid:2.5", "lambdarank"),
    ] {
        let expected = text.parse::<Naive>().err().unwrap();
        for calibration in [&[][..], rows] {
            let err = Calibrated::new(&text, calibration).err().unwrap();
            assert!(matches!(err, Error::Model(_)));
            assert_eq!(err.to_string(), expected.to_string());
        }
    }
}

#[test]
fn cancellation_preserves_tree_order_and_f64_precision() {
    let trees = ["1e16", "1", "-1e16", "1.0000000000000002"]
        .map(|v| format!("num_leaves=1\nnum_cat=0\nleaf_value={v}\nis_linear=0\nshrinkage=1"));
    let text = model("regression", &trees);
    let reference = text.parse::<Naive>().unwrap();
    let row = [0.0, 0.0];
    assert_eq!(reference.predict_raw(&row).unwrap(), 1.0000000000000002);
    let p = Calibrated::new(&text, &[&[0.9, -1.2]]).unwrap();
    check(&p, &reference, &row);
}
