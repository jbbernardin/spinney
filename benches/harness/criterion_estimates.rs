//! Fresh-only Criterion estimate reader and neutral machine-label helper.

use std::fs;
use std::path::{Path, PathBuf};

/// Resolve the Criterion output directory using Criterion's default precedence:
/// `CRITERION_HOME`, then `CARGO_TARGET_DIR/criterion`, then `target/criterion`.
pub fn criterion_output_dir() -> PathBuf {
    if let Ok(home) = std::env::var("CRITERION_HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home);
        }
    }
    if let Ok(target_dir) = std::env::var("CARGO_TARGET_DIR") {
        if !target_dir.trim().is_empty() {
            return PathBuf::from(target_dir).join("criterion");
        }
    }
    PathBuf::from("target/criterion")
}

/// Tracks a single Criterion `new/estimates.json` path across one benchmark call
/// so stale estimates written by earlier invocations are never reported.
#[derive(Clone, Debug)]
pub struct CriterionEstimateSlot {
    path: PathBuf,
    cleared_before_bench: bool,
}

impl CriterionEstimateSlot {
    /// Remove any pre-existing `estimates.json` for `(group_name, bench_name)`
    /// before invoking Criterion's `bench_function`.
    pub fn clear_before_bench(criterion_dir: &Path, group_name: &str, bench_name: &str) -> Self {
        let path = criterion_dir
            .join(group_name)
            .join(bench_name)
            .join("new")
            .join("estimates.json");
        let cleared_before_bench = match fs::remove_file(&path) {
            Ok(()) => true,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
            Err(_) => false,
        };
        Self {
            path,
            cleared_before_bench,
        }
    }

    /// Read Criterion's `median.point_estimate` (in nanoseconds) only if this
    /// slot was cleared before `bench_function` and freshly written during this run.
    pub fn read_fresh_median_ns(&self) -> Option<f64> {
        if !self.cleared_before_bench {
            return None;
        }
        let text = fs::read_to_string(&self.path).ok()?;
        let estimate = extract_json_nested_f64(&text, "median", "point_estimate")?;
        if estimate.is_finite() && estimate > 0.0 {
            Some(estimate)
        } else {
            None
        }
    }
}

/// Extract a numeric field from a nested JSON object section such as
/// `{"median": {"point_estimate": 123.4}}`.
pub fn extract_json_nested_f64(json: &str, section: &str, field: &str) -> Option<f64> {
    let value: serde_json::Value = serde_json::from_str(json).ok()?;
    value.get(section)?.get(field)?.as_f64()
}

/// Derive a neutral, deterministic machine identifier from a raw hostname so
/// reports distinguish hosts without recording personal hostnames.
pub fn machine_label_from_hostname(hostname: &str) -> String {
    let trimmed = hostname.trim();
    if trimmed.is_empty() {
        return "host-unknown".to_string();
    }
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for &byte in trimmed.as_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("host-{:012x}", hash & 0xffff_ffff_ffff)
}
