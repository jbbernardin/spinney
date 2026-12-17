//! Keep each example workload in sync with the full benchmark report.
use std::collections::BTreeMap;

type Workload<'a> = (&'a str, &'a str, &'a str, &'a str);

fn measurements(text: &str) -> BTreeMap<Workload<'_>, BTreeMap<&str, [&str; 3]>> {
    let mut cases = BTreeMap::<_, BTreeMap<_, _>>::new();
    for line in text.lines().filter(|line| line.starts_with("| ")) {
        let cells: Vec<_> = line.trim_matches('|').split('|').map(str::trim).collect();
        if cells.len() < 8 || cells[1].parse::<usize>().is_err() {
            continue;
        }
        let dataset = match cells[0] {
            "Wisconsin" => "breast_cancer_wisconsin",
            "Synthetic" => "synthetic",
            other => other,
        };
        let engine = match cells[4] {
            "LightGBM C API" => "lightgbm_c_api",
            "quickscorer-rs" => "quickscorer_rs",
            "Naive" => "naive",
            "Flat" => "flat",
            "Scorer" => "scorer",
            other => other,
        };
        let leaves = cells[2].rsplit('/').next().unwrap();
        let engines = cases
            .entry((dataset, cells[1], leaves, cells[3]))
            .or_default();
        let old = engines.insert(engine, [cells[5], cells[6], cells[7]]);
        assert!(old.is_none(), "duplicate measurement: {line}");
    }
    cases
}

#[test]
fn readme_reports_complete_workloads_with_the_original_measurements() {
    let full = measurements(include_str!("../benches/scorer-results.md"));
    let excerpt = measurements(include_str!("../README.md"));
    assert!(!excerpt.is_empty());
    for (case, engines) in excerpt {
        assert_eq!(full.get(&case), Some(&engines), "workload {case:?}");
    }
}
