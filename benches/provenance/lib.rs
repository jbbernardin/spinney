//! Toolchain and dependency versions captured only for benchmark builds.

pub const BUILD_RUSTC_VERSION: &str = env!("SPINNEY_BUILD_RUSTC_VERSION");
pub const BUILD_FLAGS: &str = env!("SPINNEY_BUILD_FLAGS");
pub const BOSK_VERSION: &str = env!("SPINNEY_BOSK_VERSION");
pub const CRITERION_VERSION: &str = env!("SPINNEY_CRITERION_VERSION");
pub const QUICKSCORER_VERSION: &str = env!("SPINNEY_QUICKSCORER_VERSION");

/// Raw scoring signature emitted by the static_trees example.
pub type GeneratedRaw = fn(&[f64]) -> Option<f64>;

// Defines `STATIC_SETTINGS` and `STATIC_MODELS`. The build script stages the
// registry named by `SPINNEY_BENCH_STATIC_REGISTRY`, or an empty fallback.
include!(concat!(env!("OUT_DIR"), "/static_registry.rs"));

/// Generator settings for this build, absent when static benchmarking is off.
pub fn generated_settings() -> Option<&'static str> {
    STATIC_SETTINGS
}

/// Resolve a scorer only for an exact byte match with a generated model.
pub fn generated_raw(model: &[u8]) -> Option<GeneratedRaw> {
    STATIC_MODELS
        .iter()
        .find(|(bytes, _)| *bytes == model)
        .map(|&(_, raw)| raw)
}
