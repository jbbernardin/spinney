//! Exercise standalone scorers through their public prediction functions.
mod common;
#[path = "../examples/static_trees.rs"]
mod static_trees;

use common::{model, tree};
use spinney::{Naive, Predictor};
use static_trees::generate_with_blocks;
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

fn check(source: &str, text: &str, rows: &[[f64; 2]]) {
    let reference = text.parse::<Naive>().unwrap();
    let path = std::env::temp_dir().join(format!(
        "spinney-blocks-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    fs::write(dir.0.join("scorer.rs"), source).unwrap();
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
        assert_eq!(scorer::predict(&row).map(f64::to_bits), Some(prediction), "prediction {row:?}");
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

fn constant(value: &str) -> String {
    tree("", "", "", "", "", value)
}

#[test]
fn cancellation_across_block_boundaries_preserves_rounding() {
    // At each boundary, summing the negative constant with 1 first loses 1.
    for size in [2, 3, 5] {
        let mut trees = vec![constant("0"); size - 1];
        trees.extend([
            tree("0", "0", "0", "-1", "-2", "18014398509481984 0"),
            constant("-18014398509481984"),
            constant("1"),
        ]);
        let text = model("regression", &trees);
        check(
            &generate_with_blocks(&text, size).unwrap(),
            &text,
            &[[0., 0.], [1., 0.]],
        );
    }
}

fn mixed_model() -> String {
    model(
        "binary sigmoid:0.03125",
        &[
            tree("0", "0", "0", "-1", "-2", "1 0"),
            tree("0", "-1e-36", "2", "-1", "-2", "2 0"),
            tree("0", "1", "4", "-1", "-2", "4 0"),
            tree("0", "-1", "6", "-1", "-2", "8 0"),
            tree("0", "0", "8", "-1", "-2", "16 0"),
            tree("0", "-1e-36", "10", "-1", "-2", "32 0"),
            tree(
                "1",
                "1.0000000000000002",
                "0",
                "-1",
                "-2",
                "64.00000000000001 0",
            ),
            constant("-48"),
        ],
    )
}

fn edge_rows() -> Vec<[f64; 2]> {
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
    .into_iter()
    .map(|x| [x, x])
    .chain([[0., 2.], [2., 0.]])
    .collect()
}

#[test]
fn binary_defaults_thresholds_and_short_final_blocks() {
    let text = mixed_model();
    for size in [1, 2, 3, 8, usize::MAX] {
        check(
            &generate_with_blocks(&text, size).unwrap(),
            &text,
            &edge_rows(),
        );
    }
}

#[test]
fn deep_helpers_in_separate_blocks_read_their_own_features() {
    // The last two splits need normalization and zero-as-missing on a
    // feature first used beyond two levels of outlined subtrees.
    let chain = |root: &str, feature: &str, decision: &str, leaf: &str| {
        let prefix = |value: &str| vec![value; 64].join(" ");
        let indices = |range: std::ops::RangeInclusive<i32>| {
            range.map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
        };
        tree(
            &format!("{} {feature} {feature}", prefix(root)),
            &format!("{} -1e-36 1", prefix("0")),
            &format!("{} 8 {decision}", prefix("0")),
            &indices(-66..=-1),
            &format!("{} -67", indices(1..=65)),
            &format!("{} {leaf}", indices(1..=66)),
        )
    };
    let text = model(
        "regression",
        &[
            constant("0.25"),
            chain("0", "1", "4", "100"),
            constant("-2"),
            chain("1", "0", "6", "200"),
        ],
    );
    let mut rows = edge_rows();
    for [x, _] in edge_rows() {
        rows.extend([[2., x], [x, 2.]]);
    }
    check(&generate_with_blocks(&text, 2).unwrap(), &text, &rows);
}

#[test]
fn rejects_zero_and_invalid_models() {
    let unsupported = model("lambdarank", &[constant("1")]);
    for (text, size) in [(&mixed_model()[..], 0), ("invalid", 1), (&unsupported, 2)] {
        assert!(
            !generate_with_blocks(text, size)
                .unwrap_err()
                .trim()
                .is_empty()
        );
    }
}

#[test]
fn cli_scores_default_and_blocked_models_and_rejects_bad_sizes() {
    let text = mixed_model();
    let path = std::env::temp_dir().join(format!("spinney-blocks-cli-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    let file = dir.0.join("model.txt");
    fs::write(&file, &text).unwrap();
    let invoke = |args: &[&str]| {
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
            .arg(&file)
            .output()
            .unwrap()
    };
    let max = usize::MAX.to_string();
    for args in [&[][..], &["--block-trees", "3"], &["--block-trees", &max]] {
        let output = invoke(args);
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        check(
            std::str::from_utf8(&output.stdout).unwrap(),
            &text,
            &edge_rows(),
        );
    }
    let overflow = format!("{max}0");
    for args in [
        &["--block-trees"][..],
        &["--block-trees", "0"],
        &["--block-trees", "-1"],
        &["--block-trees", "abc"],
        &["--block-trees", &overflow],
    ] {
        let output = invoke(args);
        assert_eq!(output.status.code(), Some(1), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(
            !String::from_utf8_lossy(&output.stderr).trim().is_empty(),
            "{args:?}"
        );
    }
}
