//! Contracts shared by the benchmark driver and standalone reporting tests.

use std::collections::HashMap;

/// Single-row predictors included in the baseline study.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Baseline {
    LightGbmCApi,
    Bosk,
    Lleaves,
    QuickScorerRs,
    Naive,
    Flat,
    Scorer,
    Ranked,
    /// Optional static_trees scorer in a complete runtime and external study.
    Generated,
}

/// Engines that must be compared together on a shared set of inputs.
pub const ENGINES: [Baseline; 4] = [
    Baseline::Naive,
    Baseline::Flat,
    Baseline::Scorer,
    Baseline::Ranked,
];

/// Select all applicable predictors using the adapter's inclusive leaf limit.
pub fn baselines(leaves: usize, quickscorer_limit: usize) -> Vec<Baseline> {
    let mut selected = vec![Baseline::LightGbmCApi, Baseline::Bosk, Baseline::Lleaves];
    if leaves <= quickscorer_limit {
        selected.push(Baseline::QuickScorerRs);
    }
    selected
}

/// Identity of a generated model and its evaluation data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Case<'a> {
    pub dataset: &'a str,
    pub trees: usize,
    pub leaves: usize,
    pub features: usize,
}

/// Required provenance for a single benchmark invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run<'a> {
    pub id: &'a str,
    pub machine: &'a str,
    pub cpu: &'a str,
    pub os: &'a str,
    pub compiler_version: &'a str,
    pub flags: &'a str,
}

/// Elapsed nanoseconds for individual predictions by one baseline.
#[derive(Clone, Copy, Debug)]
pub struct Measurement<'a> {
    pub run: Run<'a>,
    pub case: Case<'a>,
    pub baseline: Baseline,
    pub samples_ns: &'a [u64],
}

/// Statistics for one baseline, retaining the model and run provenance.
#[derive(Debug)]
pub struct ReportRow<'a> {
    pub run: Run<'a>,
    pub case: Case<'a>,
    pub baseline: Baseline,
    pub median_ns: f64,
    pub p99_ns: f64,
    pub ns_per_tree: f64,
}

/// Build a comparison for one case from one run on one machine.
/// Require one nonempty sample set per eligible baseline and complete
/// provenance. Use the midpoint median, nearest-rank p99 and median per tree.
/// Reject invalid comparisons with a diagnostic instead of filling gaps.
pub fn report<'a>(
    measurements: &[Measurement<'a>],
    quickscorer_limit: usize,
) -> Result<Vec<ReportRow<'a>>, String> {
    let Some(first) = measurements.first() else {
        return Err("cannot build report from empty measurements".to_string());
    };

    let run = first.run;
    let case = first.case;

    validate_run(&run)?;
    validate_case(&case)?;

    let mut eligible = baselines(case.leaves, quickscorer_limit);
    // Keep external-only studies valid. Engine comparisons, including the
    // optional generated scorer, require all Spinney engines alongside the
    // full applicable set of external baselines.
    let generated = measurements
        .iter()
        .any(|m| m.baseline == Baseline::Generated);
    if generated || measurements.iter().any(|m| ENGINES.contains(&m.baseline)) {
        eligible.extend(ENGINES);
    }
    if generated {
        eligible.push(Baseline::Generated);
    }
    let mut seen: HashMap<Baseline, &'a [u64]> = HashMap::with_capacity(eligible.len());

    for measurement in measurements {
        if measurement.run != run {
            return Err("measurements must share identical run and machine provenance".to_string());
        }
        if measurement.case != case {
            return Err("measurements must belong to the same model and dataset case".to_string());
        }
        if !eligible.contains(&measurement.baseline) {
            return Err(format!(
                "baseline {:?} is not eligible for leaves={} with quickscorer limit={}",
                measurement.baseline, case.leaves, quickscorer_limit
            ));
        }
        if measurement.samples_ns.is_empty() {
            return Err(format!(
                "baseline {:?} measurement has no latency samples",
                measurement.baseline
            ));
        }
        if seen
            .insert(measurement.baseline, measurement.samples_ns)
            .is_some()
        {
            return Err(format!(
                "duplicate measurement for baseline {:?}",
                measurement.baseline
            ));
        }
    }

    for &baseline in &eligible {
        if !seen.contains_key(&baseline) {
            return Err(format!(
                "missing measurement for eligible baseline {:?}",
                baseline
            ));
        }
    }

    let mut rows = Vec::with_capacity(eligible.len());
    for baseline in eligible {
        let samples = seen[&baseline];
        let (median_ns, p99_ns) = summarize_samples(samples);
        rows.push(ReportRow {
            run,
            case,
            baseline,
            median_ns,
            p99_ns,
            ns_per_tree: median_ns / case.trees as f64,
        });
    }

    Ok(rows)
}

fn validate_run(run: &Run<'_>) -> Result<(), String> {
    for (field, value) in [
        ("id", run.id),
        ("machine", run.machine),
        ("cpu", run.cpu),
        ("os", run.os),
        ("compiler_version", run.compiler_version),
        ("flags", run.flags),
    ] {
        if value.trim().is_empty() {
            return Err(format!("incomplete run provenance: missing {field}"));
        }
    }
    Ok(())
}

fn validate_case(case: &Case<'_>) -> Result<(), String> {
    if case.dataset.trim().is_empty() {
        return Err("case dataset must not be empty".to_string());
    }
    if case.trees == 0 {
        return Err("case trees must be greater than zero".to_string());
    }
    if case.leaves == 0 {
        return Err("case leaves must be greater than zero".to_string());
    }
    if case.features == 0 {
        return Err("case features must be greater than zero".to_string());
    }
    Ok(())
}

fn summarize_samples(samples_ns: &[u64]) -> (f64, f64) {
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();

    let median_ns = if n % 2 == 1 {
        sorted[n / 2] as f64
    } else {
        (sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0
    };

    let p99_rank = ((n as u128) * 99).div_ceil(100) as usize;
    let p99_ns = sorted[p99_rank.saturating_sub(1).min(n - 1)] as f64;

    (median_ns, p99_ns)
}
