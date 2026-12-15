//! Contracts shared by the benchmark driver and standalone reporting tests.

/// Single-row predictors included in the baseline study.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Baseline {
    LightGbmCApi,
    Bosk,
    Lleaves,
    QuickScorerRs,
}

/// Select all applicable predictors using the adapter's inclusive leaf limit.
pub fn baselines(_leaves: usize, _quickscorer_limit: usize) -> Vec<Baseline> {
    unimplemented!("select eligible baselines")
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
    _measurements: &[Measurement<'a>],
    _quickscorer_limit: usize,
) -> Result<Vec<ReportRow<'a>>, String> {
    unimplemented!("summarize comparable single-row measurements")
}
