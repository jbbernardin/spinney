//! Capture exact compile-time rustc version, build flags and baseline crate versions
//! for benchmark provenance reporting.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

/// Names a generated Rust registry written by `scripts/bench_static.py`.
const REGISTRY_ENV: &str = "SPINNEY_BENCH_STATIC_REGISTRY";

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=../../Cargo.lock");

    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_version = Command::new(&rustc)
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "rustc (version unavailable)".to_string());

    let profile = env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let opt_level = env::var("OPT_LEVEL").unwrap_or_else(|_| "unknown".to_string());
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());
    let debug = env::var("DEBUG").unwrap_or_else(|_| "unknown".to_string());

    let encoded_rustflags = env::var("CARGO_ENCODED_RUSTFLAGS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.split('\x1f').collect::<Vec<_>>().join(" "));
    let plain_rustflags = env::var("RUSTFLAGS").ok().filter(|s| !s.trim().is_empty());
    let rustflags_desc = match encoded_rustflags.or(plain_rustflags) {
        Some(flags) => flags,
        None => "(none)".to_string(),
    };

    let build_flags = format!(
        "profile={profile}, opt-level={opt_level}, debug={debug}, target={target}, rustflags={rustflags_desc}"
    );

    println!("cargo:rustc-env=SPINNEY_BUILD_RUSTC_VERSION={rustc_version}");
    println!("cargo:rustc-env=SPINNEY_BUILD_FLAGS={build_flags}");

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let lock_path = Path::new(&manifest_dir).join("../../Cargo.lock");
    let lock_text = fs::read_to_string(&lock_path).unwrap_or_default();

    let bosk_ver = extract_lock_package(&lock_text, "bosk")
        .unwrap_or_else(|| "0.1 (from Cargo.toml)".to_string());
    let criterion_ver = extract_lock_package(&lock_text, "criterion")
        .unwrap_or_else(|| "0.5 (from Cargo.toml)".to_string());
    let quickscorer_ver = extract_lock_package(&lock_text, "quickscorer")
        .unwrap_or_else(|| "0.1.0 (git rev 8314d03b5ef2d15385f8d0cd86d8f281d11b2d49)".to_string());

    println!("cargo:rustc-env=SPINNEY_BOSK_VERSION={bosk_ver}");
    println!("cargo:rustc-env=SPINNEY_CRITERION_VERSION={criterion_ver}");
    println!("cargo:rustc-env=SPINNEY_QUICKSCORER_VERSION={quickscorer_ver}");

    stage_registry();
}

/// Extract `version` (and git revision if present) for a named package in `Cargo.lock`.
fn extract_lock_package(lock_text: &str, package_name: &str) -> Option<String> {
    let target_line = format!("name = \"{package_name}\"");
    let mut in_target = false;
    let mut version: Option<String> = None;
    let mut source: Option<String> = None;

    for raw_line in lock_text.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if in_target {
                break;
            }
            continue;
        }
        if !in_target {
            if line == target_line {
                in_target = true;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("version = ") {
            version = rest
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(ToOwned::to_owned);
        } else if let Some(rest) = line.strip_prefix("source = ") {
            source = rest
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(ToOwned::to_owned);
        }
    }

    let ver = version?;
    if let Some(src) = source {
        if let Some((_, rev)) = src.split_once('#') {
            return Some(format!("{ver} (git rev {rev})"));
        }
    }
    Some(ver)
}

/// Stage the trusted SPINNEY_BENCH_STATIC_REGISTRY in OUT_DIR or emit an
/// empty fallback. Track both the environment and the selected input file.
fn stage_registry() {
    println!("cargo:rerun-if-env-changed={REGISTRY_ENV}");
    let out_dir = env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR for build scripts");
    let staged = Path::new(&out_dir).join("static_registry.rs");
    let code = match env::var_os(REGISTRY_ENV) {
        Some(path) => {
            let path = Path::new(&path);
            println!("cargo:rerun-if-changed={}", path.display());
            fs::read_to_string(path).unwrap_or_else(|err| {
                panic!(
                    "{REGISTRY_ENV} names {}, which cannot be read: {err}",
                    path.display()
                )
            })
        }
        None => "const STATIC_SETTINGS: Option<&str> = None;\n\
                 static STATIC_MODELS: &[(&[u8], GeneratedRaw)] = &[];\n"
            .to_string(),
    };
    fs::write(&staged, code)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", staged.display()));
}
