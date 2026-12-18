//! Compile standalone mask scorers and compare their public API with Naive.
mod common;
#[path = "../examples/mask_trees.rs"]
mod mask_trees;

use common::{model, tree};
use mask_trees::generate;
use spinney::{Naive, Predictor};
use std::{fmt::Write, fs, path::PathBuf, process::Command};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(command: &mut Command) -> Vec<u8> {
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{command:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn check(source: &[u8], reference: &Naive, rows: &[Vec<f64>]) {
    let path = std::env::temp_dir().join(format!(
        "spinney-mask-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    fs::write(dir.0.join("scorer.rs"), source).unwrap();

    let width = rows[0].len();
    let mut driver = format!(
        r#"#![forbid(unsafe_code)]
mod scorer;
fn main() {{
    for size in [0, {width} - 1, {width} + 1] {{
        let row = vec![0.0; size];
        assert_eq!(scorer::predict_raw(&row), None);
        assert_eq!(scorer::predict(&row), None);
    }}
    for (bits, raw, prediction) in [
"#
    );
    for row in rows {
        let bits: Vec<_> = row.iter().map(|x| x.to_bits()).collect();
        let raw = reference.predict_raw(row).unwrap().to_bits();
        let prediction = reference.predict(row).unwrap().to_bits();
        writeln!(driver, "({bits:?}, {raw}, {prediction}),").unwrap();
    }
    driver.push_str(
        r#"    ] {
        let row = bits.map(f64::from_bits);
        let score: Option<f64> = scorer::predict_raw(&row);
        let output: Option<f64> = scorer::predict(&row);
        assert_eq!(score.map(f64::to_bits), Some(raw), "raw {row:?}");
        let expected = f64::from_bits(prediction);
        let actual = output.unwrap();
        assert!((actual - expected).abs() <= expected.abs() * 1e-12,
                "prediction {row:?}: got {actual}, expected {expected}");
    }
}"#,
    );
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
    check(generate(text).unwrap().as_bytes(), &reference, rows);
}

fn fixture(name: &str) -> (String, Vec<Vec<f64>>) {
    let read = |file: &str| fs::read_to_string(format!("tests/fixtures/{name}/{file}")).unwrap();
    let rows = read("inputs.csv")
        .lines()
        .map(|line| line.split(',').map(|s| s.parse().unwrap()).collect())
        .collect();
    (read("model.txt"), rows)
}

#[test]
fn cli_stdout_is_a_standalone_binary_scorer() {
    let (text, rows) = fixture("binary_basic");
    let reference = text.parse::<Naive>().unwrap();
    let source = run(Command::new(env!("CARGO")).args([
        "run",
        "--offline",
        "--quiet",
        "--example",
        "mask_trees",
        "--",
        "tests/fixtures/binary_basic/model.txt",
    ]));
    check(&source, &reference, &rows);
}

#[test]
fn scores_small_fixtures() {
    for name in [
        "regression_basic",
        "missing_nan",
        "missing_zero",
        "single_leaf",
    ] {
        let (text, rows) = fixture(name);
        compare(&text, &rows);
    }
}

#[test]
fn mixed_missing_modes_at_shared_cuts() {
    // Each bit of the raw score records a distinct default or comparison.
    let text = model(
        "binary sigmoid:0.03125",
        &[
            tree("0", "-1e-36", "0", "-1", "-2", "1 0"),
            tree("0", "0", "2", "-1", "-2", "2 0"),
            tree("0", "0", "4", "-1", "-2", "4 0"),
            tree("0", "-1e-36", "6", "-1", "-2", "8 0"),
            tree("0", "0", "8", "-1", "-2", "16 0"),
            tree("0", "-1e-36", "10", "-1", "-2", "32 0"),
            tree("1", "1", "4", "-1", "-2", "64 0"),
        ],
    );
    let z = f64::from(1e-35_f32);
    let outside = f64::from_bits(z.to_bits() + 1);
    let values = [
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
        f64::INFINITY,
        f64::NAN,
    ];
    let rows: Vec<_> = values
        .into_iter()
        .flat_map(|x| values.map(|y| vec![x, y]))
        .collect();
    compare(&text, &rows);
}

#[test]
fn tree_order_and_adjacent_floats_are_exact() {
    let text = model(
        "regression",
        &[
            tree("", "", "", "", "", "18014398509481984"),
            tree("", "", "", "", "", "-18014398509481984"),
            tree("1", "1", "0", "-1", "-2", "0 2"),
            tree(
                "1",
                "1.0000000000000002",
                "0",
                "-1",
                "-2",
                "1.0000000000000002 8.000000000000002",
            ),
        ],
    );
    compare(
        &text,
        &[1.0, 1.0000000000000002, 1.0000000000000004].map(|y| vec![0.0, y]),
    );
}

// Reverse leaf indices so file order differs from DFS order.
fn chain(leaves: usize) -> String {
    let n = leaves - 1;
    let join = |values: Vec<String>| values.join(" ");
    tree(
        &vec!["0"; n].join(" "),
        &join((1..=n).map(|i| i.to_string()).collect()),
        &vec!["2"; n].join(" "),
        &join((2..=leaves).rev().map(|i| format!("-{i}")).collect()),
        &join((1..n).map(|i| i.to_string()).chain(["-1".into()]).collect()),
        &join((1..=leaves).map(|i| i.to_string()).collect()),
    )
}

#[test]
fn every_leaf_at_mask_boundaries_and_exact_rank_ties() {
    for leaves in [16, 17, 32] {
        let text = model(
            "regression",
            &[
                chain(leaves),
                tree(
                    "1 0 1",
                    "2 1 0",
                    "0 0 0",
                    "2 -3 -4",
                    "1 -1 -2",
                    "0 100 200 300",
                ),
                tree("", "", "", "", "", "0.5"),
            ],
        );
        let rows: Vec<_> = (1..leaves)
            .flat_map(|i| {
                let x = i as f64;
                [vec![x, 1.0], vec![f64::from_bits(x.to_bits() + 1), 3.0]]
            })
            .chain([
                vec![1.0, 3.0],
                vec![f64::INFINITY, f64::INFINITY],
                vec![f64::NAN, f64::NAN],
            ])
            .collect();
        compare(&text, &rows);
    }
}

fn rejects_valid_model(text: &str) {
    text.parse::<Naive>().unwrap();
    let error = generate(text).expect_err("model exceeds generator limits");
    assert!(!error.trim().is_empty());
}

#[test]
fn rejects_33_leaves_even_after_a_small_tree() {
    rejects_valid_model(&model("regression", &[chain(2), chain(33)]));
}

#[test]
fn rejects_excessive_mask_table() {
    // Distinct cuts give over 67 million mask entries from a small input.
    let trees: Vec<_> = (0..8192)
        .map(|i| tree("0", &i.to_string(), "0", "-1", "-2", "1 2"))
        .collect();
    rejects_valid_model(&model("regression", &trees));
}

#[test]
fn rejects_malformed_and_unsupported_models() {
    let ranking = model("lambdarank", &[chain(2)]);
    for text in ["invalid", &ranking] {
        assert!(!generate(text).unwrap_err().trim().is_empty());
    }
}
