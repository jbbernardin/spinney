//! Criterion entry point for the single-row baseline study.

use criterion::{Criterion, criterion_group, criterion_main};

pub mod support;

/// Load generated cases, prepare each eligible baseline outside the timing
/// loop, and collect individual single-row latencies for the run report.
fn benchmark_baselines(_criterion: &mut Criterion) {
    unimplemented!("run the single-row baselines")
}

criterion_group!(baselines, benchmark_baselines);
criterion_main!(baselines);
