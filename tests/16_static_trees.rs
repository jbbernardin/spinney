//! Compile each generated module as a standalone scorer and exercise its public API.
mod common;
#[path = "../examples/static_trees.rs"]
mod static_trees;

use common::{model, tree};
use spinney::{Naive, Predictor};
use static_trees::generate;
use std::{fmt::Write, fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(command: &mut Command) {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{command:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn check(source: String, reference: &Naive, rows: &[Vec<f64>]) {
    let path = std::env::temp_dir().join(format!(
        "spinney-static-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    fs::write(dir.0.join("scorer.rs"), source).unwrap();

    let width = rows[0].len();
    let mut driver = String::from(
        r#"#![forbid(unsafe_code)]
mod scorer;
fn check(row: &[f64], bits: u64, expected: f64) {
    let raw: Option<f64> = scorer::predict_raw(row);
    let prediction: Option<f64> = scorer::predict(row);
    assert_eq!(raw.unwrap().to_bits(), bits, "raw for {row:?}");
    let actual = prediction.unwrap();
    assert!((actual - expected).abs() <= expected.abs() * 1e-12,
            "prediction for {row:?}: got {actual}, expected {expected}");
}
fn main() {
"#,
    );
    for size in [width - 1, width + 1] {
        writeln!(
            driver,
            "assert_eq!(scorer::predict_raw(&[0.0; {size}]), None);
                          assert_eq!(scorer::predict(&[0.0; {size}]), None);"
        )
        .unwrap();
    }
    for row in rows {
        let raw = reference.predict_raw(row).unwrap().to_bits();
        let output = reference.predict(row).unwrap().to_bits();
        driver.push_str("check(&[");
        for x in row {
            write!(driver, "f64::from_bits({}),", x.to_bits()).unwrap();
        }
        writeln!(driver, "], {raw}, f64::from_bits({output}));").unwrap();
    }
    driver.push('}');
    fs::write(dir.0.join("main.rs"), driver).unwrap();
    let exe = dir
        .0
        .join(format!("verify{}", std::env::consts::EXE_SUFFIX));
    run(Command::new("rustc")
        .current_dir(&dir.0)
        .args(["--edition=2024", "main.rs", "-o"])
        .arg(&exe));
    run(&mut Command::new(exe));
}

fn compare(text: &str, rows: &[Vec<f64>]) {
    let reference = text.parse::<Naive>().unwrap();
    check(generate(text).unwrap(), &reference, rows);
}

#[test]
fn compiles_and_scores_fixtures() {
    for name in [
        "binary_basic",
        "leaves_255",
        "missing_nan",
        "missing_zero",
        "regression_basic",
        "single_leaf",
    ] {
        let read =
            |file: &str| fs::read_to_string(format!("tests/fixtures/{name}/{file}")).unwrap();
        let rows: Vec<Vec<f64>> = read("inputs.csv")
            .lines()
            .map(|line| line.split(',').map(|s| s.parse().unwrap()).collect())
            .collect();
        compare(&read("model.txt"), &rows);
    }
}

#[test]
fn ordinary_splits_preserve_precision_and_tree_order() {
    let constant = |value| tree("", "", "", "", "", value);
    let text = model(
        "regression",
        &[
            constant("18014398509481984"),
            constant("-18014398509481984"),
            tree("0", "0", "0", "-1", "-2", "1 2"),
            tree("0", "-1e-36", "2", "-1", "-2", "4 0"),
            tree(
                "0",
                "1.0000000000000002",
                "2",
                "-1",
                "-2",
                "0 8.000000000000002",
            ),
        ],
    )
    .replace("feature_names=x y", "feature_names=type */");
    compare(&text, &edge_rows());
}

fn edge_rows() -> Vec<Vec<f64>> {
    let z = f64::from(1e-35_f32);
    let outside = f64::from_bits(z.to_bits() + 1);
    [
        f64::NAN,
        f64::NEG_INFINITY,
        -outside,
        -z,
        -1e-36,
        -0.0,
        0.0,
        1e-36,
        z,
        outside,
        1.0,
        1.0000000000000002,
        1.0000000000000004,
        f64::INFINITY,
    ]
    .map(|x| vec![x, 42.0])
    .into()
}

#[test]
fn mixed_defaults_and_non_unit_sigmoid() {
    let text = model(
        "binary sigmoid:0.125",
        &[
            tree("0", "1", "0", "-1", "-2", "1 0"),
            tree("0", "-1", "2", "-1", "-2", "2 0"),
            tree("0", "1", "4", "-1", "-2", "4 0"),
            tree("0", "-1", "6", "-1", "-2", "8 0"),
            tree("0", "0", "8", "-1", "-2", "16 0"),
            tree("0", "-1e-36", "10", "-1", "-2", "32 0"),
        ],
    );
    compare(&text, &edge_rows());
}

#[test]
fn rejects_invalid_or_unsupported_input() {
    let ranking = model("lambdarank", &[tree("", "", "", "", "", "1")]);
    for input in ["invalid", &ranking] {
        assert!(!generate(input).unwrap_err().trim().is_empty());
    }
}

#[test]
fn deep_chain_compiles_or_reports_depth_limit() {
    let n = 512;
    let repeat = |x: &str| vec![x; n].join(" ");
    let join = |v: Vec<String>| v.join(" ");
    let left = join((1..=n).map(|i| format!("-{i}")).collect());
    let right = join(
        (1..n)
            .map(|i| i.to_string())
            .chain([format!("-{}", n + 1)])
            .collect(),
    );
    let leaves = join((0..=n).map(|i| i.to_string()).collect());
    let text = model(
        "regression",
        &[tree(
            &repeat("0"),
            &repeat("0"),
            &repeat("2"),
            &left,
            &right,
            &leaves,
        )],
    );
    let reference = text.parse::<Naive>().unwrap();
    match generate(&text) {
        Ok(source) => check(source, &reference, &edge_rows()),
        Err(message) => {
            let msg = message.to_lowercase();
            assert!(
                ["depth", "deep", "recursion", "nesting"]
                    .iter()
                    .any(|word| msg.contains(word)),
                "{message}"
            );
        }
    }
}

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
    check(generate(&text).unwrap(), &reference, &rows);
}
