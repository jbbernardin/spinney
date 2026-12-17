//! Contract tests using arithmetic sequences, never benchmark results.

#[path = "../benches/support/mod.rs"]
mod support;

use std::collections::HashSet;
use support::Baseline::*;
use support::{Baseline, Case, Measurement, Run, baselines, report};

const ALWAYS: [Baseline; 3] = [LightGbmCApi, Bosk, Lleaves];
const ALL: [Baseline; 4] = [LightGbmCApi, Bosk, Lleaves, QuickScorerRs];

// A test parameter, independent of the installed adapter's actual capacity.
const LIMIT: usize = 127;

fn comparison() -> [Measurement<'static>; 4] {
    ALL.map(|baseline| Measurement {
        run: Run {
            id: "run-a",
            machine: "host-a",
            cpu: "test-cpu",
            os: "test-os",
            compiler_version: "test-version",
            flags: "-C opt-level=3",
        },
        case: Case {
            dataset: "synthetic",
            trees: 100,
            leaves: LIMIT,
            features: 30,
        },
        baseline,
        samples_ns: &[3, 1, 2],
    })
}

fn rejected(input: &[Measurement<'_>]) {
    let error = report(input, LIMIT).expect_err("invalid comparison accepted");
    assert!(!error.trim().is_empty());
}

#[test]
fn quickscorer_is_included_up_to_the_supplied_limit() {
    for (leaves, limit, expected) in [
        (31, LIMIT, &ALL[..]),
        (127, LIMIT, &ALL[..]),
        (255, LIMIT, &ALWAYS[..]),
        (127, 64, &ALWAYS[..]),
    ] {
        let selected = baselines(leaves, limit);
        assert_eq!(selected.len(), expected.len());
        assert_eq!(
            HashSet::<_>::from_iter(selected),
            HashSet::from_iter(expected.iter().copied())
        );
    }
}

#[test]
fn statistics_are_per_baseline_and_preserve_provenance() {
    let sequence: Vec<_> = (1..=100).rev().collect();
    let mut input = comparison();
    input[0].samples_ns = &sequence;
    let rows = report(&input, LIMIT).unwrap();
    assert_eq!(rows.len(), ALL.len());
    for measurement in input {
        let row = rows
            .iter()
            .find(|row| row.baseline == measurement.baseline)
            .unwrap();
        assert_eq!(row.run, measurement.run);
        assert_eq!(row.case, measurement.case);
        let (median, p99) = if row.baseline == LightGbmCApi {
            (50.5, 99.0)
        } else {
            (2.0, 3.0)
        };
        assert_eq!(row.median_ns, median);
        assert_eq!(row.p99_ns, p99);
        assert_eq!(row.ns_per_tree, median / 100.0);
    }
}

#[test]
fn large_models_require_only_supported_baselines() {
    let mut input = comparison();
    for item in &mut input {
        item.case.leaves = 255;
        item.case.trees = 2000;
        item.case.features = 200;
    }
    let rows = report(&input[..3], LIMIT).unwrap();
    assert_eq!(rows.len(), 3);
    for baseline in ALWAYS {
        let row = rows.iter().find(|row| row.baseline == baseline).unwrap();
        assert_eq!(row.ns_per_tree, 2.0 / 2000.0);
    }
    rejected(&input);
}

#[test]
fn missing_duplicate_or_empty_measurements_are_rejected() {
    rejected(&[]);
    let input = comparison();
    for index in 0..input.len() {
        let mut partial = input.to_vec();
        partial.remove(index);
        rejected(&partial);
        let mut duplicate = input.to_vec();
        duplicate.push(input[index]);
        rejected(&duplicate);
        let mut empty = input;
        empty[index].samples_ns = &[];
        rejected(&empty);
    }
}

#[test]
fn comparisons_cannot_mix_runs_hosts_or_models() {
    let run = comparison()[0].run;
    for other in [
        Run { id: "run-b", ..run },
        Run {
            machine: "host-b",
            ..run
        },
        Run {
            flags: "-C opt-level=2",
            ..run
        },
    ] {
        let mut input = comparison();
        input[1].run = other;
        rejected(&input);
    }
    let case = comparison()[0].case;
    for other in [
        Case {
            dataset: "other",
            ..case
        },
        Case { trees: 500, ..case },
        Case { leaves: 31, ..case },
        Case {
            features: 200,
            ..case
        },
    ] {
        let mut input = comparison();
        input[2].case = other;
        rejected(&input);
    }
}

#[test]
fn incomplete_provenance_is_rejected_even_when_shared() {
    let run = comparison()[0].run;
    for incomplete in [
        Run { id: "", ..run },
        Run { machine: "", ..run },
        Run { cpu: "", ..run },
        Run { os: "", ..run },
        Run {
            compiler_version: "",
            ..run
        },
        Run { flags: "", ..run },
    ] {
        let mut input = comparison();
        for item in &mut input {
            item.run = incomplete;
        }
        rejected(&input);
    }
}
