//! Shared acceptance checks against the official LightGBM reference corpus.
use spinney::{Error, Predictor};
use std::{fs, path::Path, str::FromStr};

pub fn check_fixtures<P: Predictor + FromStr<Err = Error>>() {
    for name in [
        "binary_basic",
        "leaves_255",
        "missing_nan",
        "missing_zero",
        "regression_basic",
        "single_leaf",
    ] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        let read = |file: &str| fs::read_to_string(dir.join(file)).unwrap();
        let model = read("model.txt").parse::<P>().unwrap();
        let inputs = read("inputs.csv");
        let raw = read("raw.csv");
        let transformed = read("transformed.csv");
        let rows = inputs.lines().count();
        assert!(rows > 0, "{name}: empty fixture");
        assert_eq!(raw.lines().count(), rows, "{name}: raw length");
        assert_eq!(
            transformed.lines().count(),
            rows,
            "{name}: transformed length"
        );
        let scores = raw.lines().zip(transformed.lines());
        for (index, (input, (score, output))) in inputs.lines().zip(scores).enumerate() {
            let row: Vec<f64> = input.split(',').map(|x| x.parse().unwrap()).collect();
            let expected_raw = score.parse::<f64>().unwrap();
            let actual_raw = model.predict_raw(&row).unwrap();
            assert_eq!(
                actual_raw.to_bits(),
                expected_raw.to_bits(),
                "{name} row {index}: expected raw {expected_raw:?}, got {actual_raw:?}"
            );
            let expected = output.parse::<f64>().unwrap();
            let actual = model.predict(&row).unwrap();
            assert!(
                (actual - expected).abs() <= 1e-12 * expected.abs(),
                "{name} row {index}: expected transformed {expected:?}, got {actual:?}"
            );
        }
    }
}
