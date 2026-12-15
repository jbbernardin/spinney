//! Ticket 1 contracts. These checks require no prediction API or local plan.

use std::{fs, path::Path, process::Command};

fn read(file: &str) -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(file))
        .unwrap_or_else(|error| panic!("cannot read {file}: {error}"))
}

#[test]
fn library_metadata() {
    assert_eq!(env!("CARGO_PKG_NAME"), "spinney");
    assert!(
        read("Cargo.toml").lines().any(|line| {
            let Some((key, value)) = line.split_once('=') else {
                return false;
            };
            key.trim() == "edition"
                && matches!(
                    value.split('#').next().unwrap().trim(),
                    "\"2024\"" | "'2024'"
                )
        }),
        "use Rust edition 2024"
    );
}

#[test]
fn minimum_rust_version() {
    assert!(
        matches!(env!("CARGO_PKG_RUST_VERSION"), "1.85" | "1.85.0"),
        "declare Rust 1.85 as the minimum supported version"
    );
}

#[test]
fn dual_license_metadata() {
    assert_eq!(env!("CARGO_PKG_LICENSE"), "MIT OR Apache-2.0");
}

#[test]
fn readme_marks_spinney_as_pre_alpha() {
    let text = read("README.md").to_lowercase();
    assert!(text.contains("spinney"));
    assert!(text.contains("pre-alpha"), "mark the project pre-alpha");
}

fn check_pointer(file: &str) {
    assert!(
        read(file).contains("PLAN.md"),
        "{file} must point to PLAN.md"
    );
}

#[test]
fn agents_points_to_plan() {
    check_pointer("AGENTS.md");
}

#[test]
fn claude_points_to_plan() {
    check_pointer("CLAUDE.md");
}

fn check_license(file: &str, clauses: &[&str]) {
    let text = read(file)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    for clause in clauses {
        assert!(text.contains(clause), "{file} missing clause: {clause}");
    }
}

#[test]
fn mit_license_includes_grant_conditions_and_disclaimer() {
    check_license(
        "LICENSE-MIT",
        &[
            "copyright",
            "permission is hereby granted, free of charge",
            "the above copyright notice and this permission notice",
            "in no event shall the authors or copyright holders be liable",
            "other dealings in the software",
        ],
    );
}

#[test]
fn apache_license_includes_terms_through_section_nine() {
    check_license(
        "LICENSE-APACHE",
        &[
            "apache license version 2.0, january 2004",
            "grant of copyright license",
            "grant of patent license",
            "redistribution",
            "submission of contributions",
            "trademarks",
            "disclaimer of warranty",
            "limitation of liability",
            "accepting warranty or additional liability",
            "end of terms and conditions",
        ],
    );
}

#[test]
fn repository_ignores_environment_and_build_outputs() {
    for path in [".env", "target/debug/libspinney.rlib"] {
        let output = Command::new("git")
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .args(["check-ignore", "--no-index", "--verbose", "--", path])
            .output()
            .expect("run git check-ignore");
        let rule = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success()
                && rule.starts_with(".gitignore:")
                && !rule
                    .splitn(3, ':')
                    .nth(2)
                    .unwrap_or_default()
                    .starts_with('!'),
            "expected repository .gitignore to exclude {path}, got {output:?}"
        );
    }
}
