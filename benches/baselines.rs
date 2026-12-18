//! Criterion entry point for the single-row baseline study.
//!
//! Workflow:
//! 1. Generate models and evaluation rows (not committed):
//!    `python3 scripts/generate_benchmarks.py --output target/benchmarks`
//! 2. Run the full comparison in one invocation:
//!    `cargo bench --bench baselines`
//!
//! Environment variables:
//! - `SPINNEY_BENCH_DIR`: directory containing generated cases (default `target/benchmarks`)
//! - `SPINNEY_PYTHON`: Python interpreter with `lightgbm` and `lleaves` (default `python3`)
//! - `SPINNEY_LIGHTGBM_LIB`: explicit path to `lib_lightgbm.so` / `lib_lightgbm.dylib`
//! - `SPINNEY_RUN_ID`: explicit run identifier for the report filename
//! - `SPINNEY_MACHINE`: explicit neutral machine label (default: hashed hostname)
//! - `SPINNEY_REPORT_SAMPLES`: single-row samples per baseline for median, p99 and ns/tree (default `1000`)
//!
//! `scripts/bench_static.py` adds the optional `generated` static scorer to
//! the same run. See `docs/bench-static.md`.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use criterion::{Criterion, criterion_group, criterion_main};

pub(crate) mod adapters;
#[path = "harness/criterion_estimates.rs"]
mod criterion_estimates;
pub mod support;

use adapters::{
    AgreementSummary, BaselineDetail, F64_AGREEMENT_MIXED_TOL, Predictor, QUICKSCORER_LEAF_LIMIT,
    QUICKSCORER_MAX_DIVERGENT_ROWS, QUICKSCORER_MEDIAN_MIXED_TOL, QUICKSCORER_ROW_MIXED_TOL,
    prepare_baseline, verify_baseline_agreement,
};
use criterion_estimates::{
    CriterionEstimateSlot, criterion_output_dir, machine_label_from_hostname,
};
use support::{Baseline, Case, Measurement, ReportRow, Run, report};

const DEFAULT_BENCH_DIR: &str = "target/benchmarks";
const DEFAULT_REPORT_SAMPLES: usize = 1000;

struct LoadedCase {
    dir_name: String,
    dataset: String,
    trees: usize,
    requested_leaves: usize,
    leaves: usize,
    features: usize,
    model_path: PathBuf,
    rows: Vec<Vec<f64>>,
}

struct OwnedRun {
    id: String,
    machine: String,
    cpu: String,
    os: String,
    compiler_version: String,
    flags: String,
}

impl OwnedRun {
    fn as_ref(&self) -> Run<'_> {
        Run {
            id: &self.id,
            machine: &self.machine,
            cpu: &self.cpu,
            os: &self.os,
            compiler_version: &self.compiler_version,
            flags: &self.flags,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TimerCharacteristics {
    pub(crate) resolution_ns: u64,
    pub(crate) overhead_ns: u64,
}

pub(crate) struct RenderedCaseRow {
    pub(crate) dataset: String,
    pub(crate) trees: usize,
    pub(crate) requested_leaves: usize,
    pub(crate) actual_leaves: usize,
    pub(crate) features: usize,
    pub(crate) baseline: Baseline,
    pub(crate) median_ns: f64,
    pub(crate) p99_ns: f64,
    pub(crate) ns_per_tree: f64,
    pub(crate) criterion_median_ns: Option<f64>,
    pub(crate) agreement: AgreementSummary,
}

/// Select the full study for this build, respecting the QuickScorer leaf limit.
pub(crate) fn study_baselines(leaves: usize) -> Vec<Baseline> {
    let mut study = support::baselines(leaves, QUICKSCORER_LEAF_LIMIT);
    study.extend(support::ENGINES);
    if spinney_bench_provenance::generated_settings().is_some() {
        study.push(Baseline::Generated);
    }
    study
}

pub(crate) fn baseline_label(baseline: Baseline) -> &'static str {
    match baseline {
        Baseline::LightGbmCApi => "lightgbm_c_api",
        Baseline::Bosk => "bosk",
        Baseline::Lleaves => "lleaves",
        Baseline::QuickScorerRs => "quickscorer_rs",
        Baseline::Naive => "naive",
        Baseline::Flat => "flat",
        Baseline::Scorer => "scorer",
        Baseline::Ranked => "ranked",
        Baseline::Generated => "generated",
    }
}

fn baseline_sort_key(baseline: Baseline) -> u8 {
    match baseline {
        Baseline::LightGbmCApi => 0,
        Baseline::Bosk => 1,
        Baseline::Lleaves => 2,
        Baseline::QuickScorerRs => 3,
        Baseline::Naive => 4,
        Baseline::Flat => 5,
        Baseline::Scorer => 6,
        Baseline::Ranked => 7,
        Baseline::Generated => 8,
    }
}

fn run_command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

fn detect_cpu() -> String {
    #[cfg(target_os = "macos")]
    if let Some(brand) = run_command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        return brand;
    }

    #[cfg(target_os = "linux")]
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(value) = line.strip_prefix("model name") {
                if let Some((_, name)) = value.split_once(':') {
                    let trimmed = name.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }

    run_command_stdout("uname", &["-m"]).unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

fn collect_run_provenance() -> OwnedRun {
    let id = std::env::var("SPINNEY_RUN_ID")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| {
            let secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            format!("run-{secs}-{}", std::process::id())
        });

    let machine = std::env::var("SPINNEY_MACHINE")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            let raw_host = run_command_stdout("hostname", &[])
                .or_else(|| std::env::var("HOSTNAME").ok())
                .unwrap_or_default();
            machine_label_from_hostname(&raw_host)
        });

    let cpu = detect_cpu();
    let os = run_command_stdout("uname", &["-srm"])
        .unwrap_or_else(|| format!("{} {}", std::env::consts::OS, std::env::consts::ARCH));
    let compiler_version = spinney_bench_provenance::BUILD_RUSTC_VERSION.to_string();
    let flags = spinney_bench_provenance::BUILD_FLAGS.to_string();

    OwnedRun {
        id,
        machine,
        cpu,
        os,
        compiler_version,
        flags,
    }
}

/// Measure `Instant::now()` tick resolution and back-to-back call overhead.
fn measure_timer_characteristics() -> TimerCharacteristics {
    // Warm up clock path.
    for _ in 0..1_000 {
        black_box(Instant::now().elapsed());
    }

    // Measure smallest non-zero tick increment observed by Instant::now().
    let mut min_step = u64::MAX;
    for _ in 0..1_000 {
        let start = Instant::now();
        let mut elapsed_ns = 0u64;
        while elapsed_ns == 0 {
            elapsed_ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        }
        if elapsed_ns < min_step {
            min_step = elapsed_ns;
        }
    }
    let resolution_ns = if min_step == u64::MAX { 1 } else { min_step };

    // Measure median back-to-back Instant::now().elapsed() overhead.
    let mut overhead_samples = Vec::with_capacity(10_000);
    for _ in 0..10_000 {
        let start = Instant::now();
        let elapsed = start.elapsed();
        black_box(elapsed);
        overhead_samples.push(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
    }
    overhead_samples.sort_unstable();
    let overhead_ns = overhead_samples[overhead_samples.len() / 2];

    TimerCharacteristics {
        resolution_ns,
        overhead_ns,
    }
}

#[derive(serde::Deserialize)]
struct CaseMetadata {
    dataset: String,
    trees: usize,
    requested_leaves: Option<usize>,
    leaves: usize,
    features: usize,
    rows: usize,
}

// Check each tree before using the metadata to normalize latency or select adapters.
fn model_shape(model: &str) -> Result<(usize, usize), String> {
    let mut trees = 0;
    let mut max_leaves = 0;
    let mut awaiting_leaves = false;
    for line in model.lines().take_while(|line| *line != "end of trees") {
        if let Some(index) = line.strip_prefix("Tree=") {
            if awaiting_leaves || index.parse::<usize>() != Ok(trees) {
                return Err(format!(
                    "invalid tree ordering or missing num_leaves at Tree={index}"
                ));
            }
            trees += 1;
            awaiting_leaves = true;
        } else if let Some(count) = line.strip_prefix("num_leaves=") {
            let leaves = count.parse::<usize>().map_err(|e| e.to_string())?;
            if !awaiting_leaves || leaves == 0 {
                return Err(format!("invalid or duplicate num_leaves={count}"));
            }
            max_leaves = max_leaves.max(leaves);
            awaiting_leaves = false;
        }
    }
    if trees == 0 || awaiting_leaves {
        return Err("missing tree or num_leaves".into());
    }
    Ok((trees, max_leaves))
}

fn load_rows_csv(path: &Path, expected_features: usize) -> Result<Vec<Vec<f64>>, String> {
    let text = fs::read_to_string(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    let mut rows = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut row = Vec::with_capacity(expected_features);
        for token in line.split(',') {
            let value = token.trim().parse::<f64>().map_err(|err| {
                format!(
                    "invalid float `{token}` at {} line {}: {err}",
                    path.display(),
                    line_idx + 1
                )
            })?;
            row.push(value);
        }
        if row.len() != expected_features {
            return Err(format!(
                "row {} in {} has {} features, expected {}",
                line_idx + 1,
                path.display(),
                row.len(),
                expected_features
            ));
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Err(format!("no evaluation rows found in {}", path.display()));
    }
    Ok(rows)
}

fn load_cases(bench_dir: &Path) -> Result<Vec<LoadedCase>, String> {
    if !bench_dir.exists() {
        return Err(format!(
            "benchmark directory {} does not exist. Generate models first with: python3 scripts/generate_benchmarks.py --output {}",
            bench_dir.display(),
            bench_dir.display()
        ));
    }

    let mut subdirs: Vec<PathBuf> = fs::read_dir(bench_dir)
        .map_err(|err| format!("failed to read {}: {err}", bench_dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.is_dir() && path.join("case.json").exists())
        .collect();
    subdirs.sort();

    if subdirs.is_empty() {
        return Err(format!(
            "no benchmark cases found in {}. Run: python3 scripts/generate_benchmarks.py --output {}",
            bench_dir.display(),
            bench_dir.display()
        ));
    }

    let mut cases = Vec::with_capacity(subdirs.len());
    for dir in subdirs {
        let dir_name = dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("case")
            .to_string();
        let meta_path = dir.join("case.json");
        let meta_text = fs::read_to_string(&meta_path)
            .map_err(|err| format!("failed to read {}: {err}", meta_path.display()))?;
        let CaseMetadata {
            dataset,
            trees,
            requested_leaves,
            leaves,
            features,
            rows: expected_rows,
        } = serde_json::from_str(&meta_text)
            .map_err(|err| format!("invalid {}: {err}", meta_path.display()))?;
        let requested_leaves = requested_leaves.unwrap_or(leaves);
        let model_path = dir.join("model.txt");
        let model = fs::read_to_string(&model_path)
            .map_err(|err| format!("failed to read {}: {err}", model_path.display()))?;
        let actual =
            model_shape(&model).map_err(|err| format!("{}: {err}", model_path.display()))?;
        if actual != (trees, leaves) {
            return Err(format!(
                "{dir_name}: case.json declares {trees} trees and {leaves} maximum leaves, model.txt has {} trees and {} maximum leaves",
                actual.0, actual.1
            ));
        }

        let rows = load_rows_csv(&dir.join("rows.csv"), features)?;
        if rows.len() != expected_rows {
            return Err(format!(
                "case {} lists {} rows in case.json, but rows.csv has {}",
                dir_name,
                expected_rows,
                rows.len()
            ));
        }

        cases.push(LoadedCase {
            dir_name,
            dataset,
            trees,
            requested_leaves,
            leaves,
            features,
            model_path,
            rows,
        });
    }

    Ok(cases)
}

fn sample_single_row_latencies(
    predictor: &mut dyn Predictor,
    row_count: usize,
    sample_count: usize,
    timer: TimerCharacteristics,
) -> Vec<u64> {
    for row_index in 0..row_count {
        black_box(predictor.predict_row(black_box(row_index)));
    }

    let mut samples = Vec::with_capacity(sample_count);
    for step in 0..sample_count {
        let row_index = step % row_count;
        let start = Instant::now();
        let output = predictor.predict_row(black_box(row_index));
        let elapsed = start.elapsed();
        black_box(output);
        let raw_ns = u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX);
        samples.push(raw_ns.saturating_sub(timer.overhead_ns));
    }
    samples
}

pub(crate) fn format_report(
    run: Run<'_>,
    timer: TimerCharacteristics,
    report_samples: usize,
    details: &BTreeMap<u8, BaselineDetail>,
    rows: &[RenderedCaseRow],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Baseline Single-Row Latency Report");
    let _ = writeln!(out);
    let _ = writeln!(out, "- Run ID: `{}`", run.id);
    let _ = writeln!(out, "- Machine: `{}`", run.machine);
    let _ = writeln!(out, "- CPU: `{}`", run.cpu);
    let _ = writeln!(out, "- OS: `{}`", run.os);
    let _ = writeln!(out, "- Compiler: `{}`", run.compiler_version);
    let _ = writeln!(out, "- Flags: `{}`", run.flags);
    let _ = writeln!(
        out,
        "- Criterion: `{}`",
        spinney_bench_provenance::CRITERION_VERSION
    );
    let _ = writeln!(
        out,
        "- Timer: resolution `{} ns`, median back-to-back overhead `{} ns`",
        timer.resolution_ns, timer.overhead_ns
    );
    let _ = writeln!(
        out,
        "- Output mode: raw score (margin) across all baselines; every baseline is verified against LightGBM C API raw scores on all evaluation rows before timing"
    );
    let _ = writeln!(
        out,
        "- Sampling: single-row overhead-subtracted `Instant` samples (`N={report_samples}`, sequential row cycling `0..row_count` after a full warmup pass) summarized by `support::report()` for `Median (ns)`, `p99 (ns)`, and `ns / tree`; fresh Criterion adaptive-batching medians (`estimates.json` cleared before each benchmark) shown in `Criterion median (ns)` as a cross-check"
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "## Baselines");
    let _ = writeln!(out);
    for detail in details.values() {
        let path_part = match &detail.library_path {
            Some(_) if detail.baseline == Baseline::Lleaves => {
                ", per-case fingerprinted shared libraries".to_owned()
            }
            Some(p) => format!(
                ", library=`{}`",
                Path::new(p)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            ),
            None => String::new(),
        };
        let _ = writeln!(
            out,
            "- `{}`: version=`{}`{path_part}, settings=`{}`",
            baseline_label(detail.baseline),
            detail.version,
            detail.settings
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Results");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Dataset | Trees | Leaves (req/act) | Features | Baseline | Median (ns) | p99 (ns) | ns / tree | Criterion median (ns) | Max diff vs LightGBM |"
    );
    let _ = writeln!(out, "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|");

    let mut missing_criterion_estimates = false;
    let mut qs_total_cases = 0usize;
    let mut qs_total_divergent_rows = 0usize;
    let mut qs_total_rows = 0usize;

    for row in rows {
        let crit_str = match row.criterion_median_ns {
            Some(est) => format!("{est:.1}"),
            None => {
                missing_criterion_estimates = true;
                "n/a".to_string()
            }
        };
        let diff_str = match row.baseline {
            Baseline::LightGbmCApi => "0 (ref)".to_string(),
            Baseline::QuickScorerRs => {
                qs_total_cases += 1;
                qs_total_divergent_rows += row.agreement.f32_divergent_rows;
                qs_total_rows += row.agreement.rows_checked;
                format!(
                    "{:.2e} ({}/{} >tol)",
                    row.agreement.max_abs_diff,
                    row.agreement.f32_divergent_rows,
                    row.agreement.rows_checked
                )
            }
            Baseline::Bosk
            | Baseline::Lleaves
            | Baseline::Naive
            | Baseline::Flat
            | Baseline::Scorer
            | Baseline::Ranked
            | Baseline::Generated => {
                format!("{:.2e}", row.agreement.max_abs_diff)
            }
        };
        let _ = writeln!(
            out,
            "| {} | {} | {}/{} | {} | {} | {:.1} | {:.1} | {:.3} | {} | {} |",
            row.dataset,
            row.trees,
            row.requested_leaves,
            row.actual_leaves,
            row.features,
            baseline_label(row.baseline),
            row.median_ns,
            row.p99_ns,
            row.ns_per_tree,
            crit_str,
            diff_str,
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Notes");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- `Median (ns)`, `p99 (ns)`, and `ns / tree` are computed from the same single-row overhead-subtracted `Instant` sample distribution via `support::report()` and are subject to the host timer tick quantization (`{} ns`). `Criterion median (ns)` is a fresh adaptive-batching cross-check written by Criterion during this invocation.",
        timer.resolution_ns
    );
    if missing_criterion_estimates {
        let _ = writeln!(
            out,
            "- One or more `Criterion median (ns)` cells are `n/a` because Criterion did not write a fresh `estimates.json` for those benchmarks in this invocation (for example under `--test` or a name filter)."
        );
    }
    let _ = writeln!(
        out,
        "- Naive, Flat, Scorer and Ranked must match every LightGBM raw score bit for bit.\n- `f64` baselines (`bosk`, `lleaves`) must match `lightgbm_c_api` raw scores within mixed tolerance `{F64_AGREEMENT_MIXED_TOL:.0e} * max(|ref|, 1.0)` on every evaluation row."
    );
    if rows.iter().any(|row| row.baseline == Baseline::Generated) {
        let _ = writeln!(
            out,
            "- `generated` is Rust emitted by the generator listed in the settings for each exact `model.txt` in this run and compiled into the harness. It must match every LightGBM raw score bit for bit. Its timings include no load or compile cost."
        );
    }
    if qs_total_cases > 0 {
        let _ = writeln!(
            out,
            "- `quickscorer_rs` uses `f32` inputs, thresholds and leaf values and supports at most `{QUICKSCORER_LEAF_LIMIT}` leaves per tree. Agreement against LightGBM `f64` raw scores uses a per-row mixed tolerance of `{QUICKSCORER_ROW_MIXED_TOL:.0e} * max(|ref|, 1.0)` (absolute `{QUICKSCORER_ROW_MIXED_TOL:.0e}` for `|ref| <= 1.0`, relative `{QUICKSCORER_ROW_MIXED_TOL:.0e}` for `|ref| > 1.0`), a median mixed tolerance of `{QUICKSCORER_MEDIAN_MIXED_TOL:.0e} * max(median(|ref|), 1.0)`, and a hard cap of at most `{QUICKSCORER_MAX_DIVERGENT_ROWS}` divergent rows per case. Across {qs_total_cases} eligible cases ({qs_total_rows} total rows), {qs_total_divergent_rows} rows exceeded the per-row mixed tolerance."
        );
    }
    let _ = writeln!(
        out,
        "- `bosk` 0.1.0 has no raw-score API; for binary models its in-memory header is normalized to `objective=regression` so all engines execute raw-score traversal."
    );

    out
}

/// Load generated cases, prepare and verify agreement of each eligible baseline
/// outside the timing loop, run Criterion, and collect single-row latencies.
fn benchmark_baselines(criterion: &mut Criterion) {
    let bench_dir = std::env::var("SPINNEY_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_BENCH_DIR));
    let report_samples = std::env::var("SPINNEY_REPORT_SAMPLES")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(DEFAULT_REPORT_SAMPLES);

    let cases = load_cases(&bench_dir).unwrap_or_else(|err| panic!("{err}"));
    if spinney_bench_provenance::generated_settings().is_some() {
        assert_eq!(
            cases.len(),
            spinney_bench_provenance::generated_cases().len(),
            "case count changed after static generation"
        );
    }
    let owned_run = collect_run_provenance();
    let run = owned_run.as_ref();
    let timer = measure_timer_characteristics();

    let mut baseline_details: BTreeMap<u8, BaselineDetail> = BTreeMap::new();
    let mut rendered_rows: Vec<RenderedCaseRow> = Vec::new();

    for loaded in &cases {
        let eligible = study_baselines(loaded.leaves);
        let mut prepared: Vec<(Baseline, Box<dyn Predictor>)> = Vec::with_capacity(eligible.len());
        let mut prep_errors: Vec<String> = Vec::new();

        for &baseline in &eligible {
            match prepare_baseline(
                baseline,
                &loaded.model_path,
                &loaded.rows,
                loaded.features,
                loaded.leaves,
            ) {
                Ok(ready) => {
                    baseline_details
                        .entry(baseline_sort_key(baseline))
                        .or_insert(ready.detail);
                    prepared.push((baseline, ready.predictor));
                }
                Err(err) => prep_errors.push(format!("{}: {err}", baseline_label(baseline))),
            }
        }

        if !prep_errors.is_empty() {
            panic!(
                "cannot benchmark case `{}` because one or more eligible baselines are unavailable:\n- {}",
                loaded.dir_name,
                prep_errors.join("\n- ")
            );
        }

        // Verify cross-baseline raw-score agreement on every evaluation row before timing.
        let row_count = loaded.rows.len();
        let lgbm_idx = prepared
            .iter()
            .position(|(b, _)| *b == Baseline::LightGbmCApi)
            .expect("LightGbmCApi is always an eligible baseline");
        let reference_raw: Vec<f64> = (0..row_count)
            .map(|row_idx| prepared[lgbm_idx].1.predict_row(row_idx))
            .collect();

        let mut agreements: HashMap<Baseline, AgreementSummary> =
            HashMap::with_capacity(prepared.len());
        for (baseline, predictor) in &mut prepared {
            let candidate_raw: Vec<f64> = if *baseline == Baseline::LightGbmCApi {
                reference_raw.clone()
            } else {
                (0..row_count)
                    .map(|row_idx| predictor.predict_row(row_idx))
                    .collect()
            };
            let summary = verify_baseline_agreement(*baseline, &reference_raw, &candidate_raw)
                .unwrap_or_else(|err| {
                    panic!(
                        "agreement check failed on case `{}` for {}: {err}",
                        loaded.dir_name,
                        baseline_label(*baseline)
                    )
                });
            agreements.insert(*baseline, summary);
        }

        let mut sample_sets: Vec<(Baseline, Vec<u64>)> = Vec::with_capacity(prepared.len());
        let mut estimate_slots: HashMap<Baseline, CriterionEstimateSlot> =
            HashMap::with_capacity(prepared.len());
        let criterion_dir = criterion_output_dir();

        let mut group = criterion.benchmark_group(&loaded.dir_name);
        for (baseline, mut predictor) in prepared {
            let bench_name = baseline_label(baseline);
            let slot = CriterionEstimateSlot::clear_before_bench(
                &criterion_dir,
                &loaded.dir_name,
                bench_name,
            );
            let mut cursor = 0usize;
            group.bench_function(bench_name, |b| {
                b.iter(|| {
                    let row_index = cursor % row_count;
                    cursor = cursor.wrapping_add(1);
                    black_box(predictor.predict_row(black_box(row_index)))
                });
            });
            estimate_slots.insert(baseline, slot);

            let samples =
                sample_single_row_latencies(predictor.as_mut(), row_count, report_samples, timer);
            sample_sets.push((baseline, samples));
        }
        group.finish();

        let case = Case {
            dataset: &loaded.dataset,
            trees: loaded.trees,
            leaves: loaded.leaves,
            features: loaded.features,
        };
        let measurements: Vec<Measurement<'_>> = sample_sets
            .iter()
            .map(|(baseline, samples)| Measurement {
                run,
                case,
                baseline: *baseline,
                samples_ns: samples,
            })
            .collect();

        let report_rows: Vec<ReportRow<'_>> = report(&measurements, QUICKSCORER_LEAF_LIMIT)
            .unwrap_or_else(|err| panic!("invalid comparison for {}: {err}", loaded.dir_name));

        for row in report_rows {
            let criterion_median_ns = estimate_slots[&row.baseline].read_fresh_median_ns();
            rendered_rows.push(RenderedCaseRow {
                dataset: loaded.dataset.clone(),
                trees: loaded.trees,
                requested_leaves: loaded.requested_leaves,
                actual_leaves: loaded.leaves,
                features: loaded.features,
                baseline: row.baseline,
                median_ns: row.median_ns,
                p99_ns: row.p99_ns,
                ns_per_tree: row.ns_per_tree,
                criterion_median_ns,
                agreement: agreements[&row.baseline].clone(),
            });
        }
    }

    let markdown = format_report(
        run,
        timer,
        report_samples,
        &baseline_details,
        &rendered_rows,
    );
    println!("\n{markdown}");

    let report_path = bench_dir.join(format!("report-{}.md", run.id));
    if let Err(err) = fs::write(&report_path, &markdown) {
        eprintln!(
            "warning: failed to write benchmark report to {}: {err}",
            report_path.display()
        );
    }
}

criterion_group!(baselines, benchmark_baselines);
criterion_main!(baselines);
