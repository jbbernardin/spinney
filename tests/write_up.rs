//! Ticket 8 documentation contracts, independent of the prediction API.

use std::collections::{BTreeMap, BTreeSet};

const README: &str = include_str!("../README.md");

/// Ignore outline instructions when checking reader-facing content.
fn visible(markdown: &str) -> String {
    let mut rest = markdown;
    let mut output = String::new();
    while let Some((before, comment)) = rest.split_once("<!--") {
        output.push_str(before);
        rest = comment.split_once("-->").expect("unfinished comment").1;
    }
    output.push_str(rest);
    output
}

/// Return the body up to the next heading of equal or higher rank.
fn section(heading: &str) -> String {
    let text = visible(README);
    let mut lines = text.lines();
    assert!(
        lines.any(|line| line.trim() == heading),
        "missing {heading}"
    );
    let next_heading = if heading.starts_with("###") {
        "### "
    } else {
        "## "
    };
    let body = lines
        .take_while(|line| !line.starts_with("## ") && !line.starts_with(next_heading))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!body.trim().is_empty(), "empty {heading}");
    body.to_lowercase()
}

fn covers(body: &str, topics: &[&[&str]]) {
    for alternatives in topics {
        assert!(
            alternatives.iter().any(|term| body.contains(term)),
            "missing documentation for {alternatives:?}"
        );
    }
}

#[test]
fn usage_shows_both_predictions() {
    let usage = section("## Usage");
    let example = usage.split("```").nth(1).expect("include a code example");
    covers(
        example,
        &[
            &["load", "from_", "parse"],
            &["raw"],
            &["predict", "transform"],
            &["["],
        ],
    );
}

#[test]
fn supported_models_and_rejections_are_explicit() {
    covers(
        &section("## Supported models"),
        &[
            &["lightgbm"],
            &["text", "model.txt"],
            &["numeric"],
            &["missing", "nan"],
            &["regression"],
            &["binary"],
            &["sigmoid"],
            &["categorical"],
            &["multiclass"],
            &["ranking"],
            &["custom"],
            &["linear"],
            &["reject", "error", "fail"],
        ],
    );
}

#[test]
fn design_explains_each_traversal() {
    covers(
        &section("### Naive"),
        &[&["node", "array"], &["tree", "travers"]],
    );
    covers(
        &section("### Flat"),
        &[
            &["compact", "pack", "cache"],
            &["child", "adjacent", "contiguous"],
        ],
    );
    covers(
        &section("### Scorer"),
        &[&["bit"], &["word", "128", "unbounded"]],
    );
}

#[test]
fn accuracy_is_defined_against_lightgbm() {
    covers(
        &section("## Correctness"),
        &[
            &["lightgbm"],
            &["python"],
            &["raw"],
            &["bit"],
            &["transform", "probabilit"],
            &["relative"],
            &["1e-12", "10^-12", "10^{-12}", "10⁻¹²"],
        ],
    );
}

#[test]
fn methodology_identifies_comparable_runs() {
    covers(
        &section("## Benchmark methodology"),
        &[
            &["criterion"],
            &["synthetic"],
            &["public", "real-world"],
            &["single-row", "one row", "single row"],
            &["cpu", "processor"],
            &[
                "operating system",
                "os ",
                "os:",
                "linux",
                "macos",
                "windows",
            ],
            &["rustc", "compiler"],
            &["flags", "target-cpu"],
            &["same run", "same benchmark run", "together"],
            &["lightgbm"],
            &["c api"],
            &["bosk"],
            &["lleaves"],
            &["quickscorer-rs"],
        ],
    );
}

fn cells(line: &str) -> Vec<&str> {
    line.trim_matches('|').split('|').map(str::trim).collect()
}

#[test]
fn results_pair_measurements_with_baselines() {
    let results = section("## Results");
    let mut table = results
        .lines()
        .map(str::trim)
        .skip_while(|s| !s.starts_with('|'));
    assert_eq!(
        cells(table.next().expect("results table")),
        [
            "dataset",
            "trees",
            "leaves",
            "features",
            "engine",
            "median (ns)",
            "p99 (ns)",
            "ns/tree"
        ]
    );
    let separator = cells(table.next().expect("table separator"));
    assert_eq!(separator.len(), 8);
    assert!(
        separator
            .iter()
            .all(|cell| cell.trim_matches(':').starts_with("---"))
    );

    let mut groups = BTreeMap::new();
    for line in table.take_while(|line| line.starts_with('|')) {
        let row = cells(line);
        assert_eq!(row.len(), 8, "{line}");
        assert!(!row[0].is_empty() && !row[4].is_empty(), "{line}");
        for dimension in &row[1..4] {
            assert!(dimension.parse::<usize>().is_ok_and(|n| n > 0), "{line}");
        }
        for metric in &row[5..] {
            assert!(
                metric
                    .parse::<f64>()
                    .is_ok_and(|n| n.is_finite() && n > 0.0),
                "{line}"
            );
        }
        let engines = groups
            .entry(row[..4].to_vec())
            .or_insert_with(BTreeSet::new);
        assert!(engines.insert(row[4].trim_matches('`')), "duplicate {line}");
    }
    assert!(
        !groups.is_empty(),
        "awaiting measured comparisons from the benchmark tickets"
    );
    for (model, engines) in groups {
        for name in ["naive", "flat", "scorer", "lightgbm", "bosk", "lleaves"] {
            assert!(
                engines.iter().any(|engine| engine.contains(name)),
                "missing {name} for {model:?}"
            );
        }
    }
}

#[test]
fn discussion_interprets_the_comparisons() {
    covers(
        &section("## Discussion"),
        &[
            &["naive", "flat", "scorer"],
            &["latency", "faster", "slower", "median", "p99", "speed"],
        ],
    );
}

#[test]
fn crate_has_introductory_documentation() {
    let source = include_str!("../src/lib.rs");
    let docs = source
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("//!") || line.starts_with("#![doc"))
        .collect::<Vec<_>>()
        .join("\n")
        .to_lowercase();
    if docs.contains("readme.md") {
        covers(
            &visible(README).to_lowercase(),
            &[&["lightgbm"], &["predict", "inference"]],
        );
    } else {
        covers(&docs, &[&["lightgbm"], &["predict", "inference"]]);
    }
}

#[test]
fn package_version_is_0_1_0() {
    let manifest = include_str!("../Cargo.toml");
    let version = manifest
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(key, _)| key.trim() == "version")
        .expect("package version")
        .1;
    assert_eq!(version.trim().trim_matches('"'), "0.1.0");
}

#[test]
fn readme_introduces_the_library_and_replaces_outline_prompts() {
    let text = visible(README).to_lowercase();
    let intro = text.split("\n## ").next().unwrap();
    covers(
        intro,
        &[
            &["spinney"],
            &["lightgbm"],
            &["single-row", "single row", "one row"],
        ],
    );
    assert!(!README.contains("<!-- TODO"));
}
