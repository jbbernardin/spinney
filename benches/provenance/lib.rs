//! Toolchain and dependency versions captured only for benchmark builds.

pub const BUILD_RUSTC_VERSION: &str = env!("SPINNEY_BUILD_RUSTC_VERSION");
pub const BUILD_FLAGS: &str = env!("SPINNEY_BUILD_FLAGS");
pub const BOSK_VERSION: &str = env!("SPINNEY_BOSK_VERSION");
pub const CRITERION_VERSION: &str = env!("SPINNEY_CRITERION_VERSION");
pub const QUICKSCORER_VERSION: &str = env!("SPINNEY_QUICKSCORER_VERSION");

/// Raw scoring signature emitted by the selected scorer generator.
pub type GeneratedRaw = fn(&[f64]) -> Option<f64>;

/// One case bound by `scripts/bench_static.py` to the scorer generated for it.
#[derive(Debug)]
pub struct GeneratedCase {
    /// Canonical path of the case directory the model was read from.
    pub case_dir: &'static str,
    /// Exact `model.txt` bytes the scorer was generated from.
    pub model: &'static [u8],
    /// Fresh driver-owned directory for this case's `lleaves` artifacts.
    pub lleaves_cache: &'static str,
    /// Generated `predict_raw`.
    pub raw: GeneratedRaw,
}

// Defines `STATIC_SETTINGS` and `STATIC_CASES`. The build script stages the
// registry named by `SPINNEY_BENCH_STATIC_REGISTRY`, or an empty fallback.
include!(concat!(env!("OUT_DIR"), "/static_registry.rs"));

/// Generator settings for this build, absent when static benchmarking is off.
pub fn generated_settings() -> Option<&'static str> {
    STATIC_SETTINGS
}

/// Every case bound in this build, empty when static benchmarking is off.
pub fn generated_cases() -> &'static [GeneratedCase] {
    STATIC_CASES
}

/// Resolve a scorer only for an exact byte match with a generated model.
pub fn generated_raw(model: &[u8]) -> Option<GeneratedRaw> {
    STATIC_CASES
        .iter()
        .find(|case| case.model == model)
        .map(|case| case.raw)
}
