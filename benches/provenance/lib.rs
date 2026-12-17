//! Toolchain and dependency versions captured only for benchmark builds.

pub const BUILD_RUSTC_VERSION: &str = env!("SPINNEY_BUILD_RUSTC_VERSION");
pub const BUILD_FLAGS: &str = env!("SPINNEY_BUILD_FLAGS");
pub const BOSK_VERSION: &str = env!("SPINNEY_BOSK_VERSION");
pub const CRITERION_VERSION: &str = env!("SPINNEY_CRITERION_VERSION");
pub const QUICKSCORER_VERSION: &str = env!("SPINNEY_QUICKSCORER_VERSION");
