//! Compile standalone scorers and compare their public predictions with Naive.
mod common;
#[path = "../examples/static_trees.rs"]
mod static_trees;

use common::{model, tree};
use spinney::{Naive, Predictor};
use std::fmt::Write;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

#[test]
fn pool_indices_are_dense_and_shared_by_exact_bits() {
    let mut pool = static_trees::ValuePool::default();
    let unique = [0.0_f64, -0.0, 1.0, 1.0000000000000002, f64::from_bits(1)];
    for (i, value) in unique.into_iter().enumerate() {
        assert_eq!(pool.intern(value), i);
        assert_eq!(pool.intern(0.0), 0);
    }
    for (i, value) in unique.into_iter().enumerate().rev() {
        assert_eq!(pool.intern(value), i);
    }
    assert_eq!(pool.values().len(), unique.len());
    for (actual, expected) in pool.values().iter().zip(unique) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(text: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "spinney-pool-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&path).unwrap();
        let dir = Self(path);
        fs::write(dir.0.join("model.txt"), text).unwrap();
        dir
    }

    fn generate(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO"))
            .args([
                "run",
                "--offline",
                "--quiet",
                "--example",
                "static_trees",
                "--",
            ])
            .args(args)
            .arg(self.0.join("model.txt"))
            .output()
            .unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) -> Vec<u8> {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn check(args: &[&str], text: &str, rows: &[[f64; 2]]) {
    let reference = text.parse::<Naive>().unwrap();
    let dir = Scratch::new(text);
    fs::write(dir.0.join("scorer.rs"), success(dir.generate(args))).unwrap();
    let mut driver = String::from(
        r#"#![forbid(unsafe_code)]
mod scorer;
fn main() {
    for row in [&[0.0][..], &[0.0; 3][..]] {
        assert_eq!(scorer::predict_raw(row), None);
        assert_eq!(scorer::predict(row), None);
    }
    for (bits, raw, prediction) in [
"#,
    );
    for row in rows {
        let bits = row.map(f64::to_bits);
        let raw = reference.predict_raw(row).unwrap().to_bits();
        let prediction = reference.predict(row).unwrap().to_bits();
        writeln!(driver, "({bits:?}, {raw}, {prediction}),").unwrap();
    }
    driver.push_str(
        r#"    ] {
        let row = bits.map(f64::from_bits);
        assert_eq!(scorer::predict_raw(&row).map(f64::to_bits), Some(raw), "raw {row:?}");
        let expected = f64::from_bits(prediction);
        let actual = scorer::predict(&row).unwrap();
        assert!((actual - expected).abs() <= expected.abs() * 1e-12,
                "prediction {row:?}: {actual} vs {expected}");
    }
}"#,
    );
    fs::write(dir.0.join("main.rs"), driver).unwrap();
    let exe = dir
        .0
        .join(format!("verify{}", std::env::consts::EXE_SUFFIX));
    success(
        Command::new("rustc")
            .current_dir(&dir.0)
            .args(["--edition=2024", "main.rs", "-o"])
            .arg(&exe)
            .output()
            .unwrap(),
    );
    success(Command::new(exe).output().unwrap());
}

fn constant(value: &str) -> String {
    tree("", "", "", "", "", value)
}

fn exercise(args: &[&str]) {
    let binary = model(
        "binary sigmoid:0.03125",
        &[
            tree("0", "0", "0", "-1", "-2", "1 0"),
            tree("0", "-1e-36", "2", "-1", "-2", "2 0"),
            tree("0", "1", "4", "-1", "-2", "4 0"),
            tree("0", "-1", "6", "-1", "-2", "8 0"),
            tree("0", "0", "8", "-1", "-2", "16 0"),
            tree("0", "-1e-36", "10", "-1", "-2", "32 0"),
            tree("1", "1", "0", "-1", "-2", "64 0"),
            tree("1", "1.0000000000000002", "0", "-1", "-2", "128 0"),
            constant("-100"),
        ],
    );
    let z = f64::from(1e-35_f32);
    let outside = f64::from_bits(z.to_bits() + 1);
    let rows = [
        f64::NEG_INFINITY,
        -1.,
        -outside,
        -z,
        -1e-36,
        -0.,
        0.,
        1e-36,
        z,
        outside,
        1.,
        1.0000000000000002,
        1.0000000000000004,
        f64::INFINITY,
        f64::NAN,
    ]
    .map(|x| [x, x]);
    check(args, &binary, &rows);

    // Cross two helper boundaries before reading the second feature.
    let prefix = |last: &str| format!("{}{last}", "0 ".repeat(64));
    let indices = |range: std::ops::RangeInclusive<i32>| {
        range.map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
    };
    let chain = tree(
        &prefix("1"),
        &prefix("-1e-36"),
        &prefix("8"),
        &indices(-65..=-1),
        &format!("{} -66", indices(1..=64)),
        &format!("{}1 1.0000000000000002", "2 ".repeat(64)),
    );
    let deep = model(
        "regression",
        &[
            constant("18014398509481984"),
            constant("-18014398509481984"),
            chain,
        ],
    );
    check(
        args,
        &deep,
        &[[0., 0.], [1., -outside], [1., -z], [1., f64::NAN]],
    );

    // Threshold-only pooling has no constants to emit for this model.
    check(
        args,
        &model("regression", &[constant("0.25"), constant("0.25")]),
        &rows,
    );
}

#[test]
fn default_scorer_matches_naive() {
    exercise(&[]);
}

#[test]
fn pooled_leaves_match_naive() {
    exercise(&["--pool", "leaves"]);
}

#[test]
fn pooled_thresholds_match_naive() {
    exercise(&["--pool", "thresholds"]);
}

#[test]
fn pooled_leaves_and_thresholds_match_naive() {
    exercise(&["--pool", "all"]);
}

#[test]
fn invalid_pool_arguments_and_models_fail_without_emitting_code() {
    for (objective, args) in [
        ("regression", &["--pool"][..]),
        ("regression", &["--pool", "unknown"]),
        ("regression", &["--pool", "all", "extra"]),
        ("lambdarank", &["--pool", "all"]),
    ] {
        let output = Scratch::new(&model(objective, &[constant("1")])).generate(args);
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&output.stderr).trim().is_empty());
    }
}
