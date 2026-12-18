//! Check bucket planning and execute generated Rust against Naive.
mod common;
#[path = "../examples/mask_trees.rs"]
mod mask_trees;

use common::{model, tree};
use mask_trees::{BucketTable, generate_bucketed};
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
        "{command:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn check(text: &str, source: &[u8], rows: &[Vec<f64>]) {
    let reference = text.parse::<Naive>().unwrap();
    let path = std::env::temp_dir().join(format!(
        "spinney-buckets-{}-{:?}",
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
    for n in [0, {width} - 1, {width} + 1] {{
        let row = vec![0.0; n];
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
        assert_eq!(scorer::predict_raw(&row).map(f64::to_bits), Some(raw), "{row:?}");
        let expected = f64::from_bits(prediction);
        let actual = scorer::predict(&row).unwrap();
        assert!((actual - expected).abs() <= expected.abs() * 1e-12,
                "{row:?}: got {actual}, expected {expected}");
    }
}"#,
    );
    fs::write(dir.0.join("main.rs"), driver).unwrap();
    let exe = dir
        .0
        .join(format!("verify{}", std::env::consts::EXE_SUFFIX));
    run(Command::new("rustc")
        .current_dir(&dir.0)
        .args(["--edition=2024", "-O", "main.rs", "-o"])
        .arg(&exe));
    run(&mut Command::new(exe));
}

#[test]
fn bucketed_cli_scores_binary_fixture() {
    let path = "tests/fixtures/binary_basic/model.txt";
    let text = fs::read_to_string(path).unwrap();
    let rows: Vec<_> = fs::read_to_string("tests/fixtures/binary_basic/inputs.csv")
        .unwrap()
        .lines()
        .map(|line| line.split(',').map(|x| x.parse().unwrap()).collect())
        .collect();
    let source = run(Command::new(env!("CARGO")).args([
        "run",
        "--offline",
        "--quiet",
        "--example",
        "mask_trees",
        "--",
        "--bucketed",
        path,
    ]));
    check(&text, &source, &rows);
}

// Adjacent cuts at 1.0 must share a bucket for this wide range.
const CUTS: [f64; 9] = [
    -8.0,
    -6.0,
    -4.0,
    -2.0,
    0.0,
    1.0,
    1.0000000000000002,
    4.0,
    8.0,
];

#[test]
fn table_preserves_collisions_prefixes_and_padding() {
    let table = BucketTable::build(&CUTS, 512).unwrap();
    let size = table.buckets.len();
    assert!(size.is_power_of_two() && size <= 512);
    assert_eq!(table.min, CUTS[0]);
    assert!(table.scale.is_finite() && table.scale > 0.0);
    let index = |x: f64| ((x - table.min) * table.scale).clamp(0.0, (size - 1) as f64) as usize;
    assert_eq!(index(CUTS[5]), index(CUTS[6]));
    let mut prefix = 0;
    for (i, bucket) in table.buckets.iter().enumerate() {
        assert_eq!(bucket.prefix, prefix);
        let mut expected = [f64::INFINITY; 2];
        for (slot, &cut) in CUTS.iter().filter(|&&cut| index(cut) == i).enumerate() {
            expected[slot] = cut;
            prefix += 1;
        }
        assert_eq!(
            bucket.candidates.map(f64::to_bits),
            expected.map(f64::to_bits)
        );
    }
    assert_eq!(prefix, CUTS.len());
}

#[test]
fn planner_respects_capacity_and_unsafe_ranges() {
    let dense: Vec<_> = (0..600).map(f64::from).collect();
    assert_eq!(BucketTable::build(&dense, 512).unwrap().buckets.len(), 512);
    assert!(BucketTable::build(&dense, 511).is_none());
    assert!(BucketTable::build(&CUTS, 0).is_none());
    for cuts in [
        [1.0, 1.1, 1.2, 1.3, 1e100],
        [-f64::MAX, -1.0, 0.0, 1.0, f64::MAX],
        [0.0, 1e-320, 2e-320, 3e-320, 4e-320],
        [f64::NEG_INFINITY, -1.0, 0.0, 1.0, 2.0],
        [-2.0, -1.0, 0.0, 1.0, f64::INFINITY],
    ] {
        assert!(BucketTable::build(&cuts, 512).is_none(), "{cuts:?}");
    }
}

// Both neighbors in either order, including subnormals around zero.
fn neighbors(x: f64) -> [f64; 3] {
    if x == 0.0 {
        return [-f64::from_bits(1), x, f64::from_bits(1)];
    }
    [
        f64::from_bits(x.to_bits() - 1),
        x,
        f64::from_bits(x.to_bits() + 1),
    ]
}

#[test]
fn adjacent_cuts_and_shared_missing_modes() {
    let mut trees = Vec::new();
    // Each split controls a different bit of the score.
    for (i, cut) in CUTS
        .into_iter()
        .chain([-0.0, 0.0, -0.0, 0.0, -0.0, 0.0])
        .enumerate()
    {
        trees.push(tree(
            "0",
            &cut.to_string(),
            &(2 * (i % 6)).to_string(),
            "-1",
            "-2",
            &format!("0 {}", 1 << i),
        ));
    }
    let text = model("binary sigmoid:0.0001", &trees);
    let z = f64::from(1e-35_f32);
    let rows: Vec<_> = CUTS
        .into_iter()
        .chain([-z, z])
        .flat_map(neighbors)
        .chain([
            -0.0,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
            f64::MAX,
            -f64::MAX,
        ])
        .map(|x| vec![x, f64::NAN])
        .collect();
    check(&text, generate_bucketed(&text).unwrap().as_bytes(), &rows);
}

fn spine(leaves: usize) -> String {
    let join = |values: Vec<String>| values.join(" ");
    tree(
        &vec!["0"; leaves - 1].join(" "),
        &join((1..leaves).map(|i| i.to_string()).collect()),
        &vec!["0"; leaves - 1].join(" "),
        &join((2..=leaves).rev().map(|i| format!("-{i}")).collect()),
        &join(
            (1..leaves - 1)
                .map(|i| i.to_string())
                .chain(["-1".into()])
                .collect(),
        ),
        &join((1..=leaves).map(|i| i.to_string()).collect()),
    )
}

#[test]
fn mixed_trees_with_bucketed_and_fallback_features() {
    // A 32-leaf right spine visits every rank. The other column contains
    // crowded cuts and infinities, so it needs the normal rank search.
    let mut trees = vec![
        tree("", "", "", "", "", "18014398509481984"),
        tree("", "", "", "", "", "-18014398509481984"),
        spine(32),
        tree(
            "1 0 1",
            "2 15 1",
            "6 8 4",
            "2 -3 -4",
            "1 -1 -2",
            "0 64 128 192",
        ),
    ];
    let ys = [
        f64::NEG_INFINITY,
        1.0,
        1.1,
        1.2,
        1.3,
        2.0,
        1e100,
        f64::INFINITY,
    ];
    for y in ys {
        trees.push(tree("1", &y.to_string(), "0", "-1", "-2", "0 256"));
    }
    let text = model("regression", &trees);
    let rows: Vec<_> = (1..32)
        .map(f64::from)
        .flat_map(neighbors)
        .chain([f64::NAN, f64::NEG_INFINITY, f64::INFINITY])
        .flat_map(|x| {
            ys.into_iter()
                .chain([f64::NAN, 0.0, 1.0000000000000002, f64::MAX])
                .map(move |y| vec![x, y])
        })
        .collect();
    check(&text, generate_bucketed(&text).unwrap().as_bytes(), &rows);
}

#[test]
fn original_mask_budget_still_applies() {
    let trees: Vec<_> = (0..1024)
        .map(|i| tree("0", &i.to_string(), "0", "-1", "-2", "1 2"))
        .collect();
    let text = model("regression", &trees);
    text.parse::<Naive>().unwrap();
    assert!(!generate_bucketed(&text).unwrap_err().trim().is_empty());
}

#[test]
fn rejects_trees_wider_than_a_mask() {
    let text = model("regression", &[spine(2), spine(33)]);
    text.parse::<Naive>().unwrap();
    assert!(!generate_bucketed(&text).unwrap_err().trim().is_empty());
}
