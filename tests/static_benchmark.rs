//! Exercise the official harness without initializing native predictors or timers.
#[allow(dead_code)]
#[path = "../benches/baselines.rs"]
mod harness;

use harness::adapters::{prepare_baseline, verify_baseline_agreement};
use harness::support;
use harness::{
    RenderedCaseRow, TimerCharacteristics, baseline_label, format_report, study_baselines,
};
use spinney_bench_provenance::{generated_raw, generated_settings};
use std::{collections::BTreeMap, env, fs, path::PathBuf};
use support::Baseline::*;
use support::{Case, Measurement, Run, report};

const RUN: Run<'static> = Run {
    id: "synthetic",
    machine: "host",
    cpu: "cpu",
    os: "os",
    compiler_version: "rustc",
    flags: "test",
};

#[test]
fn raw_agreement_checks_the_last_bit_on_every_row() {
    let reference = [2.0, 0.0, 1.0];
    let summary = verify_baseline_agreement(Generated, &reference, &reference).unwrap();
    assert_eq!(summary.rows_checked, 3);
    assert_eq!(summary.max_abs_diff, 0.0);
    for wrong in [
        [2.0, -0.0, 1.0],
        [2.0, 0.0, f64::from_bits(1.0f64.to_bits() + 1)],
        [f64::NAN, 0.0, 1.0],
    ] {
        assert!(verify_baseline_agreement(Generated, &reference, &wrong).is_err());
    }
}

#[test]
fn complete_comparisons_only() {
    for leaves in [128, 129] {
        let case = Case {
            dataset: "case",
            trees: 4,
            leaves,
            features: 1,
        };
        let mut study = vec![LightGbmCApi, Bosk, Lleaves];
        if leaves == 128 {
            study.push(QuickScorerRs);
        }
        study.extend([Naive, Flat, Scorer, Ranked, Generated]);
        let mut data: Vec<_> = study
            .iter()
            .map(|&baseline| Measurement {
                run: RUN,
                case,
                baseline,
                samples_ns: &[40, 12, 4, 20],
            })
            .collect();
        let rows = report(&data, 128).unwrap();
        assert_eq!(rows.len(), study.len());
        let row = rows.iter().find(|r| r.baseline == Generated).unwrap();
        assert_eq!(
            (row.median_ns, row.p99_ns, row.ns_per_tree),
            (16.0, 40.0, 4.0)
        );
        for (i, missing) in study.iter().enumerate().take(data.len() - 1) {
            let mut partial = data.clone();
            partial.remove(i);
            assert!(report(&partial, 128).is_err(), "missing {missing:?}");
        }
        let generated = *data.last().unwrap();
        data.push(generated);
        assert!(report(&data, 128).is_err());
        data.pop();
        data.last_mut().unwrap().run.id = "other";
        assert!(report(&data, 128).is_err());
        data.pop();
        assert!(report(&data, 128).is_ok());
    }
}

#[test]
fn default_study() {
    assert_eq!(generated_settings(), None);
    assert!(generated_raw(b"unknown").is_none());
    assert_eq!(support::ENGINES, [Naive, Flat, Scorer, Ranked]);
    assert_eq!(
        study_baselines(128),
        [
            LightGbmCApi,
            Bosk,
            Lleaves,
            QuickScorerRs,
            Naive,
            Flat,
            Scorer,
            Ranked
        ]
    );
    assert_eq!(
        study_baselines(129),
        [LightGbmCApi, Bosk, Lleaves, Naive, Flat, Scorer, Ranked]
    );
}

/// The Python driver test runs this probe under Cargo with the temporary registry.
#[test]
fn compiled_study() {
    let Some(directory) = env::var_os("SPINNEY_TEST_STATIC_CASES") else {
        assert!(generated_settings().is_none());
        return;
    };
    let directory = PathBuf::from(directory);
    let settings = generated_settings().expect("registry must be enabled");
    assert!(!settings.trim().is_empty());
    if let Ok(block) = env::var("SPINNEY_TEST_BLOCK") {
        assert!(settings.contains(&block), "{settings}");
    }
    for leaves in [128, 129] {
        let mut expected = support::baselines(leaves, 128);
        expected.extend([Naive, Flat, Scorer, Ranked, Generated]);
        let actual = study_baselines(leaves);
        assert_eq!(actual.len(), expected.len());
        assert!(expected.iter().all(|b| actual.contains(b)));
    }
    let rows = [vec![-1.0], vec![1.0]];
    for (case, left) in [("a", -3.0), ("b \"#", 7.0)] {
        let path = directory.join(case).join("model.txt");
        let mut bytes = fs::read(&path).unwrap();
        let raw = generated_raw(&bytes).unwrap();
        assert_eq!(raw(&[]), None);
        assert_eq!(raw(&rows[0]), Some(left));
        let mut ready = prepare_baseline(Generated, &path, &rows, 1, 2).unwrap();
        assert_eq!(ready.detail.baseline, Generated);
        assert!(ready.detail.settings.contains(settings));
        assert!(!ready.detail.version.is_empty());
        let scores = [
            ready.predictor.predict_row(0),
            ready.predictor.predict_row(1),
        ];
        let agreement = verify_baseline_agreement(Generated, &[left, 5.0], &scores).unwrap();
        let label = baseline_label(Generated);
        assert_eq!(label.to_ascii_lowercase(), "generated");
        let report = format_report(
            RUN,
            TimerCharacteristics {
                resolution_ns: 1,
                overhead_ns: 0,
            },
            4,
            &BTreeMap::from([(0, ready.detail)]),
            &[RenderedCaseRow {
                dataset: "case".into(),
                trees: 4,
                requested_leaves: 2,
                actual_leaves: 2,
                features: 1,
                baseline: Generated,
                median_ns: 16.0,
                p99_ns: 40.0,
                ns_per_tree: 4.0,
                criterion_median_ns: Some(17.5),
                agreement,
            }],
        );
        assert!(report.contains(settings));
        assert!(
            report.contains(&format!("| {label} | 16.0 | 40.0 | 4.000 | 17.5 |")),
            "{report}"
        );
        bytes.push(b'\n');
        assert!(generated_raw(&bytes).is_none());
        let changed = directory.join("changed.txt");
        fs::write(&changed, bytes).unwrap();
        assert!(prepare_baseline(Generated, &changed, &rows, 1, 2).is_err());
    }
}
