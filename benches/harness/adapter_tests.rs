//! Benchmark adapter, model-validation, FFI, and Criterion estimate tests.
//!
//! Kept in a bench-only test target so the core library (`src/lib.rs`) remains
//! completely free of benchmark FFI code and dev-dependencies.

#[allow(dead_code)]
#[path = "../support/mod.rs"]
mod support;

#[allow(dead_code)]
#[path = "../adapters/mod.rs"]
mod adapters;

#[allow(dead_code)]
#[path = "criterion_estimates.rs"]
mod criterion_estimates;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use adapters::{
    PrepareError, QUICKSCORER_MAX_DIVERGENT_ROWS, cache_fingerprint_hex, prepare_baseline,
    validate_model_file, verify_baseline_agreement,
};
use criterion_estimates::{CriterionEstimateSlot, machine_label_from_hostname};
use support::Baseline;

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

fn temp_test_dir(prefix: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "spinney-adapter-test-{prefix}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn tiny_regression_model_txt() -> String {
    let tree0 = concat!(
        "Tree=0\n",
        "num_leaves=2\n",
        "num_cat=0\n",
        "split_feature=0\n",
        "split_gain=1\n",
        "threshold=0.5\n",
        "decision_type=2\n",
        "left_child=-1\n",
        "right_child=-2\n",
        "leaf_value=1.25 -0.75\n",
        "leaf_weight=1 1\n",
        "leaf_count=1 1\n",
        "internal_value=0\n",
        "internal_weight=2\n",
        "internal_count=2\n",
        "is_linear=0\n",
        "shrinkage=1\n",
    );
    let tree1 = concat!(
        "Tree=1\n",
        "num_leaves=2\n",
        "num_cat=0\n",
        "split_feature=1\n",
        "split_gain=1\n",
        "threshold=2.0\n",
        "decision_type=2\n",
        "left_child=-1\n",
        "right_child=-2\n",
        "leaf_value=0.5 3.5\n",
        "leaf_weight=1 1\n",
        "leaf_count=1 1\n",
        "internal_value=0\n",
        "internal_weight=2\n",
        "internal_count=2\n",
        "is_linear=0\n",
        "shrinkage=1\n",
    );
    format!(
        concat!(
            "tree\n",
            "version=v4\n",
            "num_class=1\n",
            "num_tree_per_iteration=1\n",
            "label_index=0\n",
            "max_feature_idx=1\n",
            "objective=regression\n",
            "feature_names=Column_0 Column_1\n",
            "feature_infos=[0:1] [0:1]\n",
            "tree_sizes={} {}\n",
            "\n",
            "{}\n",
            "{}\n",
            "end of trees\n",
            "\n",
            "feature_importances:\n",
            "Column_0=1\n",
            "Column_1=1\n",
            "\n",
            "parameters:\n",
            "[objective: regression]\n",
            "\n",
            "end of parameters\n",
            "\n",
            "pandas_categorical:null\n"
        ),
        tree0.len() + 1,
        tree1.len() + 1,
        tree0,
        tree1,
    )
}

fn tiny_binary_model_txt() -> String {
    tiny_regression_model_txt().replace("objective=regression", "objective=binary sigmoid:1")
}

fn tiny_single_leaf_model_txt() -> String {
    let tree0 = concat!(
        "Tree=0\n",
        "num_leaves=1\n",
        "num_cat=0\n",
        "split_feature=\n",
        "split_gain=\n",
        "threshold=\n",
        "decision_type=\n",
        "left_child=\n",
        "right_child=\n",
        "leaf_value=2.5\n",
        "is_linear=0\n",
        "shrinkage=1\n",
    );
    format!(
        concat!(
            "tree\n",
            "version=v4\n",
            "num_class=1\n",
            "num_tree_per_iteration=1\n",
            "max_feature_idx=1\n",
            "objective=regression\n",
            "feature_names=Column_0 Column_1\n",
            "tree_sizes={}\n",
            "\n",
            "{}\n",
            "end of trees\n",
        ),
        tree0.len() + 1,
        tree0,
    )
}

fn sample_rows() -> (Vec<Vec<f64>>, Vec<f64>) {
    // Tree 0: f0 <= 0.5 -> 1.25 else -0.75
    // Tree 1: f1 <= 2.0 -> 0.50 else  3.50
    let rows = vec![
        vec![0.1, 1.0], // 1.25 + 0.50 = 1.75
        vec![0.9, 1.0], // -0.75 + 0.50 = -0.25
        vec![0.1, 3.0], // 1.25 + 3.50 = 4.75
        vec![0.9, 3.0], // -0.75 + 3.50 = 2.75
    ];
    let expected_raw = vec![1.75, -0.25, 4.75, 2.75];
    (rows, expected_raw)
}

#[test]
fn model_validation_rejects_multiclass_linear_categorical_and_out_of_scope_models() {
    let dir = temp_test_dir("validate");

    let cases = [
        (
            "multiclass_header",
            tiny_regression_model_txt().replace("num_class=1", "num_class=3"),
        ),
        (
            "multi_tree_per_iter",
            tiny_regression_model_txt()
                .replace("num_tree_per_iteration=1", "num_tree_per_iteration=3"),
        ),
        (
            "multiclass_objective",
            tiny_regression_model_txt()
                .replace("objective=regression", "objective=multiclass num_class:3"),
        ),
        (
            "ranking_objective",
            tiny_regression_model_txt().replace("objective=regression", "objective=lambdarank"),
        ),
        (
            "linear_tree",
            tiny_regression_model_txt().replace("is_linear=0", "is_linear=1"),
        ),
        (
            "categorical_decision_bit_regression",
            tiny_regression_model_txt().replacen("decision_type=2", "decision_type=1", 1),
        ),
        (
            "categorical_decision_bit_default_left_binary",
            tiny_binary_model_txt().replacen("decision_type=2", "decision_type=3", 1),
        ),
        (
            "categorical_num_cat_nonzero",
            tiny_regression_model_txt().replacen("num_cat=0", "num_cat=1", 1),
        ),
        (
            "categorical_threshold_payload",
            tiny_regression_model_txt().replacen(
                "shrinkage=1\n",
                "cat_threshold=2\nshrinkage=1\n",
                1,
            ),
        ),
    ];

    let (rows, _) = sample_rows();
    for (name, content) in cases {
        let path = dir.join(format!("{name}.txt"));
        fs::write(&path, content).expect("write invalid model");
        let err = validate_model_file(&path, 2).expect_err(name);
        assert!(
            !err.is_prerequisite_unavailable(),
            "validation failure for {name} must not be classified as missing prerequisite: {err}"
        );
        assert!(
            !err.to_string().is_empty(),
            "expected diagnostic for {name}"
        );

        // prepare_baseline must also fail before loading any adapter.
        let prep_err = prepare_baseline(Baseline::Bosk, &path, &rows, 2, 2)
            .err()
            .expect(name);
        assert!(
            matches!(prep_err, PrepareError::Failed(_)),
            "expected PrepareError::Failed for {name}, got {prep_err:?}"
        );
    }

    let valid_path = dir.join("valid.txt");
    fs::write(&valid_path, tiny_regression_model_txt()).expect("write valid model");
    assert!(validate_model_file(&valid_path, 3).is_err());
    assert!(validate_model_file(&valid_path, 2).is_ok());

    let single_leaf_path = dir.join("single_leaf.txt");
    fs::write(&single_leaf_path, tiny_single_leaf_model_txt()).expect("write single leaf model");
    assert!(validate_model_file(&single_leaf_path, 2).is_ok());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rust_baselines_agree_on_regression_and_binary_raw_scores() {
    let dir = temp_test_dir("rust-agree");
    let (rows, expected_raw) = sample_rows();

    for (label, content) in [
        ("regression", tiny_regression_model_txt()),
        ("binary", tiny_binary_model_txt()),
    ] {
        let model_path = dir.join(format!("{label}.txt"));
        fs::write(&model_path, &content).expect("write model");

        for baseline in [Baseline::Bosk, Baseline::QuickScorerRs] {
            let mut prepared = prepare_baseline(baseline, &model_path, &rows, 2, 2)
                .unwrap_or_else(|err| panic!("{label}/{baseline:?} failed: {err}"));
            let preds: Vec<f64> = (0..rows.len())
                .map(|idx| prepared.predictor.predict_row(idx))
                .collect();
            let summary = verify_baseline_agreement(baseline, &expected_raw, &preds)
                .unwrap_or_else(|err| panic!("{label}/{baseline:?} disagreed: {err}"));
            assert_eq!(summary.rows_checked, rows.len());
            assert!(summary.max_abs_diff < 1e-6);
        }
    }

    // Confirm agreement check rejects raw-vs-sigmoid mismatch.
    let sigmoid_scores: Vec<f64> = expected_raw
        .iter()
        .map(|&x| 1.0 / (1.0 + (-x).exp()))
        .collect();
    assert!(verify_baseline_agreement(Baseline::Bosk, &expected_raw, &sigmoid_scores).is_err());
    assert!(
        verify_baseline_agreement(Baseline::QuickScorerRs, &expected_raw, &sigmoid_scores).is_err()
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn verify_baseline_agreement_enforces_tight_quickscorer_bound() {
    let reference = vec![0.5_f64; 100];

    // Up to QUICKSCORER_MAX_DIVERGENT_ROWS (2) isolated divergences are allowed
    // when the median remains well within QUICKSCORER_MEDIAN_MIXED_TOL.
    let mut allowed = reference.clone();
    for value in allowed.iter_mut().take(QUICKSCORER_MAX_DIVERGENT_ROWS) {
        *value += 0.05;
    }
    let summary = verify_baseline_agreement(Baseline::QuickScorerRs, &reference, &allowed)
        .expect("up to cap divergent rows should pass");
    assert_eq!(summary.f32_divergent_rows, QUICKSCORER_MAX_DIVERGENT_ROWS);

    // Exceeding the fixed cap (for example 3/100 rows) must fail.
    let mut too_many = reference.clone();
    for value in too_many.iter_mut().take(QUICKSCORER_MAX_DIVERGENT_ROWS + 1) {
        *value += 0.05;
    }
    let err = verify_baseline_agreement(Baseline::QuickScorerRs, &reference, &too_many)
        .expect_err("more than cap divergent rows must be rejected");
    assert!(
        err.contains("mixed tolerance"),
        "expected mixed tolerance diagnostic, got: {err}"
    );
}

#[test]
fn stale_criterion_estimates_are_not_reused_when_bench_is_skipped() {
    let dir = temp_test_dir("stale-estimates");
    let group = "synthetic_t100_l31_f30";
    let bench = "bosk";
    let estimates_dir = dir.join(group).join(bench).join("new");
    fs::create_dir_all(&estimates_dir).expect("create criterion new dir");
    let estimates_path = estimates_dir.join("estimates.json");

    // Seed a stale estimates.json left behind by an earlier benchmark run.
    let stale_json = r#"{"median":{"point_estimate":99999.5}}"#;
    fs::write(&estimates_path, stale_json).expect("write stale estimates");

    // Clearing the slot before bench_function must prevent reading the stale file
    // when Criterion does not write a new estimate (e.g. --test or a name filter).
    let slot = CriterionEstimateSlot::clear_before_bench(&dir, group, bench);
    assert!(!estimates_path.exists());
    assert_eq!(slot.read_fresh_median_ns(), None);

    // Once Criterion writes a fresh estimates.json during this run, it is read.
    let fresh_json = r#"{"mean":{"point_estimate":1200.0},"median":{"point_estimate":1150.25}}"#;
    fs::write(&estimates_path, fresh_json).expect("write fresh estimates");
    assert_eq!(slot.read_fresh_median_ns(), Some(1150.25));

    // Non-positive or malformed estimates must return None.
    fs::write(&estimates_path, r#"{"median":{"point_estimate":0.0}}"#).expect("write zero");
    assert_eq!(slot.read_fresh_median_ns(), None);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn machine_label_is_neutral_and_deterministic() {
    let label_a = machine_label_from_hostname("Alice-Laptop.local");
    let label_a_again = machine_label_from_hostname("Alice-Laptop.local");
    let label_b = machine_label_from_hostname("build-runner-02");

    assert_eq!(label_a, label_a_again);
    assert_ne!(label_a, label_b);
    assert!(label_a.starts_with("host-"));
    assert!(!label_a.contains("Alice"));
    assert!(!label_a.contains("Laptop"));
    assert_eq!(machine_label_from_hostname("   "), "host-unknown");
}

#[test]
fn cache_fingerprint_changes_with_model_or_settings_and_purges_stale_files() {
    let dir = temp_test_dir("cache-fp");
    let model_path = dir.join("model.txt");
    let model_v1 = tiny_regression_model_txt();
    let model_v2 = model_v1.replace("1.25", "1.50");

    let fp1 = cache_fingerprint_hex(model_v1.as_bytes(), "settings=a");
    let fp2 = cache_fingerprint_hex(model_v2.as_bytes(), "settings=a");
    let fp3 = cache_fingerprint_hex(model_v1.as_bytes(), "settings=b");
    assert_ne!(fp1, fp2);
    assert_ne!(fp1, fp3);
    assert_ne!(fp2, fp3);

    #[cfg(unix)]
    {
        let (obj1, lib1) = adapters::unix_ffi::lleaves_artifact_paths(
            &model_path,
            model_v1.as_bytes(),
            "settings=a",
        );
        let (obj2, lib2) = adapters::unix_ffi::lleaves_artifact_paths(
            &model_path,
            model_v2.as_bytes(),
            "settings=a",
        );
        assert_ne!(lib1, lib2);
        fs::write(&obj1, b"old-obj").expect("write old obj");
        fs::write(&lib1, b"old-lib").expect("write old lib");
        fs::write(dir.join("lleaves.dylib"), b"legacy").expect("write legacy lib");
        fs::write(&obj2, b"new-obj").expect("write new obj");
        fs::write(&lib2, b"new-lib").expect("write new lib");

        adapters::unix_ffi::cleanup_stale_lleaves_artifacts(&dir, &obj2, &lib2);

        assert!(!obj1.exists());
        assert!(!lib1.exists());
        assert!(!dir.join("lleaves.dylib").exists());
        assert!(obj2.exists());
        assert!(lib2.exists());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn unix_ffi_exercises_dlopen_transmute_abi_guards_and_cleanup() {
    use std::ffi::c_int;
    use std::process::Command;

    let dir = temp_test_dir("mock-ffi");
    let src_path = dir.join("mock_native.c");
    #[cfg(target_os = "macos")]
    let lib_path = dir.join("libmock_native.dylib");
    #[cfg(not(target_os = "macos"))]
    let lib_path = dir.join("libmock_native.so");

    let c_source = r#"
#include <stdint.h>
#include <string.h>

static int g_num_classes = 1;
static int g_num_features = 2;
static int g_free_config_calls = 0;
static int g_free_booster_calls = 0;
static int g_last_predict_type = -1;
static int g_last_start_iter = -99;
static int g_last_num_iter = -99;
static int g_last_data_type = -1;
static int32_t g_last_ncol = -1;
static int g_last_params_ok = 0;

void mock_configure(int num_classes, int num_features) {
    g_num_classes = num_classes;
    g_num_features = num_features;
    g_free_config_calls = 0;
    g_free_booster_calls = 0;
    g_last_predict_type = -1;
    g_last_start_iter = -99;
    g_last_num_iter = -99;
    g_last_data_type = -1;
    g_last_ncol = -1;
    g_last_params_ok = 0;
}

int mock_get_free_config_calls(void) { return g_free_config_calls; }
int mock_get_free_booster_calls(void) { return g_free_booster_calls; }
int mock_get_last_predict_type(void) { return g_last_predict_type; }
int mock_get_last_start_iter(void) { return g_last_start_iter; }
int mock_get_last_num_iter(void) { return g_last_num_iter; }
int mock_get_last_data_type(void) { return g_last_data_type; }
int32_t mock_get_last_ncol(void) { return g_last_ncol; }
int mock_get_last_params_ok(void) { return g_last_params_ok; }

const char* LGBM_GetLastError(void) {
    return "mock LightGBM error";
}

int LGBM_BoosterCreateFromModelfile(const char* filename, int* out_num_iterations, void** out) {
    if (!filename || filename[0] == '\0') {
        return -1;
    }
    *out_num_iterations = 2;
    *out = (void*)(uintptr_t)0x1234;
    return 0;
}

int LGBM_BoosterGetNumClasses(void* handle, int* out_len) {
    if (handle != (void*)(uintptr_t)0x1234) return -1;
    *out_len = g_num_classes;
    return 0;
}

int LGBM_BoosterGetNumFeature(void* handle, int* out_len) {
    if (handle != (void*)(uintptr_t)0x1234) return -1;
    *out_len = g_num_features;
    return 0;
}

int LGBM_BoosterPredictForMatSingleRowFastInit(
    void* handle,
    int predict_type,
    int start_iteration,
    int num_iteration,
    int data_type,
    int32_t ncol,
    const char* parameter,
    void** out_fast_config
) {
    if (handle != (void*)(uintptr_t)0x1234) return -1;
    g_last_predict_type = predict_type;
    g_last_start_iter = start_iteration;
    g_last_num_iter = num_iteration;
    g_last_data_type = data_type;
    g_last_ncol = ncol;
    g_last_params_ok = (parameter != NULL && strcmp(parameter, "num_threads=1") == 0) ? 1 : 0;
    *out_fast_config = (void*)(uintptr_t)0x5678;
    return 0;
}

int LGBM_BoosterPredictForMatSingleRowFast(
    void* fast_config,
    const void* data,
    int64_t* out_len,
    double* out_result
) {
    if (fast_config != (void*)(uintptr_t)0x5678) return -1;
    const double* row = (const double*)data;
    *out_len = 1;
    *out_result = row[0] * 10.0 + row[1];
    return 0;
}

int LGBM_FastConfigFree(void* fast_config) {
    if (fast_config == (void*)(uintptr_t)0x5678) {
        g_free_config_calls += 1;
        return 0;
    }
    return -1;
}

int LGBM_BoosterFree(void* handle) {
    if (handle == (void*)(uintptr_t)0x1234) {
        g_free_booster_calls += 1;
        return 0;
    }
    return -1;
}

void forest_root(const double* data, double* results, int start_idx, int end_idx) {
    if (start_idx == 0 && end_idx == 1) {
        results[0] = data[0] * 10.0 + data[1];
    } else {
        results[0] = -999.0;
    }
}
"#;
    fs::write(&src_path, c_source).expect("write mock C source");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let compile = Command::new(&cc)
        .args([
            "-shared",
            "-fPIC",
            "-o",
            &lib_path.to_string_lossy(),
            &src_path.to_string_lossy(),
        ])
        .output()
        .expect("invoke C compiler for mock FFI test");
    assert!(
        compile.status.success(),
        "failed to build mock shared lib: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let lib_str = lib_path.to_str().expect("UTF-8 mock lib path");

    // Exercise dlopen/dlsym error paths.
    assert!(adapters::unix_ffi::DynamicLibrary::open("/nonexistent/spinney_missing.so").is_err());
    let inspector = adapters::unix_ffi::DynamicLibrary::open(lib_str).expect("open mock lib");
    assert!(inspector.symbol("spinney_nonexistent_symbol").is_err());

    type ConfigureFn = unsafe extern "C" fn(c_int, c_int);
    type GetIntFn = unsafe extern "C" fn() -> c_int;
    type GetI32Fn = unsafe extern "C" fn() -> i32;

    // SAFETY: Signatures match the mock C library compiled above.
    let configure: ConfigureFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_configure").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_free_cfg: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_free_config_calls").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_free_booster: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_free_booster_calls").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_pred_type: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_predict_type").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_start_iter: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_start_iter").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_num_iter: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_num_iter").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_data_type: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_data_type").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_ncol: GetI32Fn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_ncol").unwrap()) };
    // SAFETY: Signatures match the mock C library compiled above.
    let get_params_ok: GetIntFn =
        unsafe { std::mem::transmute(inspector.symbol("mock_get_last_params_ok").unwrap()) };

    let model_path = dir.join("model.txt");
    fs::write(&model_path, tiny_regression_model_txt()).expect("write model");
    let rows = vec![vec![1.5, 0.25], vec![2.0, -0.5]];

    // 1. Happy path: verify FastInit ABI arguments, prediction values and Drop cleanup.
    // SAFETY: Calling mock configuration helper with valid integers.
    unsafe { configure(1, 2) };
    {
        let lib =
            adapters::unix_ffi::DynamicLibrary::open(lib_str).expect("open mock lib for lgbm");
        let mut prepared = adapters::unix_ffi::prepare_lightgbm_from_library(
            lib,
            "mock".to_string(),
            &model_path,
            &rows,
            2,
        )
        .expect("prepare mock lightgbm");
        assert_eq!(prepared.predictor.predict_row(0), 15.25);
        assert_eq!(prepared.predictor.predict_row(1), 19.5);
        // SAFETY: Calling mock inspection helpers with no arguments.
        unsafe {
            assert_eq!(get_pred_type(), adapters::unix_ffi::C_API_PREDICT_RAW_SCORE);
            assert_eq!(get_start_iter(), 0);
            assert_eq!(get_num_iter(), -1);
            assert_eq!(get_data_type(), adapters::unix_ffi::C_API_DTYPE_FLOAT64);
            assert_eq!(get_ncol(), 2);
            assert_eq!(get_params_ok(), 1);
        }
    }
    // SAFETY: Calling mock inspection helpers after Drop.
    unsafe {
        assert_eq!(get_free_cfg(), 1);
        assert_eq!(get_free_booster(), 1);
    }

    // 2. Multiclass rejection: must refuse before FastInit, classify as Failed, and free booster.
    // SAFETY: Calling mock configuration helper.
    unsafe { configure(3, 2) };
    let lib = adapters::unix_ffi::DynamicLibrary::open(lib_str).expect("open mock lib");
    let err = adapters::unix_ffi::prepare_lightgbm_from_library(
        lib,
        "mock".to_string(),
        &model_path,
        &rows,
        2,
    )
    .err()
    .expect("multiclass booster must be rejected");
    assert!(matches!(err, PrepareError::Failed(_)));
    assert!(
        err.to_string().contains("num_classes=3"),
        "unexpected error: {err}"
    );
    // SAFETY: Calling mock inspection helpers.
    unsafe {
        assert_eq!(get_free_cfg(), 0);
        assert_eq!(get_free_booster(), 1);
    }

    // 3. Feature-count mismatch rejection: must refuse as Failed and free booster.
    // SAFETY: Calling mock configuration helper.
    unsafe { configure(1, 5) };
    let lib = adapters::unix_ffi::DynamicLibrary::open(lib_str).expect("open mock lib");
    let err = adapters::unix_ffi::prepare_lightgbm_from_library(
        lib,
        "mock".to_string(),
        &model_path,
        &rows,
        2,
    )
    .err()
    .expect("feature mismatch must be rejected");
    assert!(matches!(err, PrepareError::Failed(_)));
    assert!(
        err.to_string().contains("5 features"),
        "unexpected error: {err}"
    );
    // SAFETY: Calling mock inspection helpers.
    unsafe {
        assert_eq!(get_free_booster(), 1);
    }

    // 4. lleaves `forest_root` ABI and cleanup.
    {
        let lib =
            adapters::unix_ffi::DynamicLibrary::open(lib_str).expect("open mock lib for lleaves");
        let mut prepared = adapters::unix_ffi::prepare_lleaves_from_library(
            lib,
            "mock".to_string(),
            "mock-settings".to_string(),
            &rows,
        )
        .expect("prepare mock lleaves");
        assert_eq!(prepared.predictor.predict_row(0), 15.25);
        assert_eq!(prepared.predictor.predict_row(1), 19.5);
    }

    drop(inspector);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn real_native_adapters_agree_when_installed() {
    let require_native = std::env::var("SPINNEY_REQUIRE_NATIVE_TESTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let dir = temp_test_dir("real-native");
    let (rows, expected_raw) = sample_rows();

    for (label, content) in [
        ("regression", tiny_regression_model_txt()),
        ("binary", tiny_binary_model_txt()),
    ] {
        let case_dir = dir.join(label);
        fs::create_dir_all(&case_dir).expect("create case dir");
        let model_path = case_dir.join("model.txt");
        fs::write(&model_path, &content).expect("write model");

        match prepare_baseline(Baseline::LightGbmCApi, &model_path, &rows, 2, 2) {
            Ok(mut lgbm) => {
                let lgbm_preds: Vec<f64> = (0..rows.len())
                    .map(|i| lgbm.predictor.predict_row(i))
                    .collect();
                verify_baseline_agreement(Baseline::LightGbmCApi, &expected_raw, &lgbm_preds)
                    .unwrap_or_else(|err| panic!("real LightGBM {label} mismatch: {err}"));
            }
            Err(PrepareError::PrerequisiteUnavailable(err)) if require_native => {
                panic!("SPINNEY_REQUIRE_NATIVE_TESTS=1 but LightGBM is unavailable: {err}");
            }
            Err(PrepareError::PrerequisiteUnavailable(_)) => {}
            Err(PrepareError::Failed(err)) => {
                panic!("LightGBM adapter failed despite library being available ({label}): {err}");
            }
        }

        match prepare_baseline(Baseline::Lleaves, &model_path, &rows, 2, 2) {
            Ok(mut ll) => {
                let ll_preds: Vec<f64> = (0..rows.len())
                    .map(|i| ll.predictor.predict_row(i))
                    .collect();
                verify_baseline_agreement(Baseline::Lleaves, &expected_raw, &ll_preds)
                    .unwrap_or_else(|err| panic!("real lleaves {label} mismatch: {err}"));
            }
            Err(PrepareError::PrerequisiteUnavailable(err)) if require_native => {
                panic!("SPINNEY_REQUIRE_NATIVE_TESTS=1 but lleaves is unavailable: {err}");
            }
            Err(PrepareError::PrerequisiteUnavailable(_)) => {}
            Err(PrepareError::Failed(err)) => {
                panic!(
                    "lleaves adapter failed despite prerequisites being available ({label}): {err}"
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
