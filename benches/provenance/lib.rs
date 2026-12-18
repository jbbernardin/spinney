//! Toolchain and dependency versions captured only for benchmark builds.

pub const BUILD_RUSTC_VERSION: &str = env!("SPINNEY_BUILD_RUSTC_VERSION");
pub const BUILD_FLAGS: &str = env!("SPINNEY_BUILD_FLAGS");
pub const BOSK_VERSION: &str = env!("SPINNEY_BOSK_VERSION");
pub const CRITERION_VERSION: &str = env!("SPINNEY_CRITERION_VERSION");
pub const QUICKSCORER_VERSION: &str = env!("SPINNEY_QUICKSCORER_VERSION");

/// Raw scoring signature emitted by the static_trees example.
pub type GeneratedRaw = fn(&[f64]) -> Option<f64>;

/// Generator settings for this build, absent when static benchmarking is off.
pub fn generated_settings() -> Option<&'static str> {
    unimplemented!()
}

/// Resolve a scorer only for an exact byte match with a generated model.
pub fn generated_raw(_model: &[u8]) -> Option<GeneratedRaw> {
    unimplemented!()
}
