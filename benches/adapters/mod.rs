//! Single-row baseline predictor adapters prepared outside the timing loop.
//!
//! All four baselines are aligned on raw-score (margin) output for in-scope
//! scalar models (`regression` and `binary` with `num_class=1`,
//! `num_tree_per_iteration=1`, no linear trees, no categorical splits). Native
//! FFI adapters for LightGBM and `lleaves` are Unix-only (`dlopen`/`dlsym`).

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use bosk::{LgbModel, Model};
use quickscorer::QuickScorer;
use spinney_bench_provenance::{GeneratedCase, generated_cases, generated_settings};

use crate::support::Baseline;

/// Maximum leaves per tree supported by quickscorer-rs (`u128` leaf bitmasks).
pub const QUICKSCORER_LEAF_LIMIT: usize = 128;

/// Mixed tolerance multiplier (`abs_diff <= tol * max(|ref|, 1.0)`) for `f64` baselines.
pub const F64_AGREEMENT_MIXED_TOL: f64 = 1e-11;

/// Per-row mixed tolerance multiplier (`abs_diff <= tol * max(|ref|, 1.0)`) for `quickscorer_rs` (`f32`).
pub const QUICKSCORER_ROW_MIXED_TOL: f64 = 1e-3;

/// Median mixed tolerance multiplier (`median_abs_diff <= tol * max(median(|ref|), 1.0)`) for `quickscorer_rs`.
pub const QUICKSCORER_MEDIAN_MIXED_TOL: f64 = 1e-4;

/// Maximum number of evaluation rows allowed to exceed `QUICKSCORER_ROW_MIXED_TOL` for `quickscorer_rs`.
pub const QUICKSCORER_MAX_DIVERGENT_ROWS: usize = 2;

/// Error returned when preparing a baseline adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrepareError {
    /// A required native runtime prerequisite (for example `lib_lightgbm`,
    /// Python `lleaves`/`llvmlite`, or the C linker) is not installed or not
    /// supported on this platform.
    PrerequisiteUnavailable(String),
    /// Model validation, loading, compilation, or ABI setup failed.
    Failed(String),
}

impl PrepareError {
    #[allow(dead_code)]
    pub fn is_prerequisite_unavailable(&self) -> bool {
        matches!(self, Self::PrerequisiteUnavailable(_))
    }
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PrerequisiteUnavailable(msg) | Self::Failed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for PrepareError {}

/// Uniform single-row predictor interface for prepared baselines.
pub trait Predictor {
    /// Predict the raw score for a single evaluation row already prepared in memory.
    fn predict_row(&mut self, row_index: usize) -> f64;
}

/// Version, path and configuration provenance recorded for one prepared baseline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaselineDetail {
    pub baseline: Baseline,
    pub version: String,
    pub library_path: Option<String>,
    pub settings: String,
}

/// Prepared baseline predictor together with its runtime provenance.
pub struct PreparedBaseline {
    pub predictor: Box<dyn Predictor>,
    pub detail: BaselineDetail,
}

/// Summary of cross-baseline prediction agreement against LightGBM raw scores.
#[derive(Clone, Debug)]
pub struct AgreementSummary {
    pub rows_checked: usize,
    pub max_abs_diff: f64,
    pub f32_divergent_rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModelObjective {
    Regression,
    Binary,
}

#[derive(Debug)]
pub(crate) struct ValidatedModel {
    pub(crate) objective: ModelObjective,
    pub(crate) content: String,
}

/// Validate that `model.txt` is an in-scope scalar numerical model before
/// passing it to any baseline (especially native C/LLVM predictors with scalar
/// output buffers).
pub(crate) fn validate_model_file(
    model_path: &Path,
    expected_features: usize,
) -> Result<ValidatedModel, PrepareError> {
    if expected_features == 0 {
        return Err(PrepareError::Failed(
            "expected_features must be greater than zero".to_string(),
        ));
    }

    let content = fs::read_to_string(model_path).map_err(|err| {
        PrepareError::Failed(format!(
            "failed to read model {}: {err}",
            model_path.display()
        ))
    })?;

    let mut objective: Option<ModelObjective> = None;
    let mut num_class: Option<usize> = None;
    let mut num_tree_per_iteration: Option<usize> = None;
    let mut max_feature_idx: Option<usize> = None;
    let mut in_trees = false;
    let mut past_trees = false;
    let mut tree_count = 0usize;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "end of trees" {
            in_trees = false;
            past_trees = true;
            continue;
        }
        if past_trees {
            continue;
        }
        if line.starts_with("Tree=") {
            in_trees = true;
            tree_count += 1;
            continue;
        }
        if in_trees {
            if let Some(val) = line.strip_prefix("is_linear=") {
                if val.trim() != "0" {
                    return Err(PrepareError::Failed(format!(
                        "unsupported linear tree (is_linear={}) in {} at line {}",
                        val.trim(),
                        model_path.display(),
                        line_idx + 1
                    )));
                }
            } else if let Some(val) = line.strip_prefix("num_cat=") {
                let num_cat = val.trim().parse::<usize>().map_err(|err| {
                    PrepareError::Failed(format!(
                        "invalid num_cat `{}` in {} at line {}: {err}",
                        val.trim(),
                        model_path.display(),
                        line_idx + 1
                    ))
                })?;
                if num_cat != 0 {
                    return Err(PrepareError::Failed(format!(
                        "unsupported categorical splits (num_cat={num_cat}) in {} at line {}",
                        model_path.display(),
                        line_idx + 1
                    )));
                }
            } else if let Some(val) = line.strip_prefix("decision_type=") {
                for token in val.split_whitespace() {
                    let bits = token.parse::<i32>().map_err(|err| {
                        PrepareError::Failed(format!(
                            "invalid decision_type `{token}` in {} at line {}: {err}",
                            model_path.display(),
                            line_idx + 1
                        ))
                    })?;
                    if (bits & 1) != 0 {
                        return Err(PrepareError::Failed(format!(
                            "unsupported categorical split in decision_type ({bits}) in {} at line {}",
                            model_path.display(),
                            line_idx + 1
                        )));
                    }
                }
            } else if let Some(val) = line.strip_prefix("cat_threshold=") {
                if !val.trim().is_empty() {
                    return Err(PrepareError::Failed(format!(
                        "unsupported categorical split payload (cat_threshold) in {} at line {}",
                        model_path.display(),
                        line_idx + 1
                    )));
                }
            }
            continue;
        }

        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        match key {
            "num_class" => {
                let parsed = value.parse::<usize>().map_err(|err| {
                    PrepareError::Failed(format!(
                        "invalid num_class `{value}` in {}: {err}",
                        model_path.display()
                    ))
                })?;
                num_class = Some(parsed);
            }
            "num_tree_per_iteration" => {
                let parsed = value.parse::<usize>().map_err(|err| {
                    PrepareError::Failed(format!(
                        "invalid num_tree_per_iteration `{value}` in {}: {err}",
                        model_path.display()
                    ))
                })?;
                num_tree_per_iteration = Some(parsed);
            }
            "max_feature_idx" => {
                let parsed = value.parse::<usize>().map_err(|err| {
                    PrepareError::Failed(format!(
                        "invalid max_feature_idx `{value}` in {}: {err}",
                        model_path.display()
                    ))
                })?;
                max_feature_idx = Some(parsed);
            }
            "objective" => {
                objective = Some(parse_supported_objective(value, model_path)?);
            }
            _ => {}
        }
    }

    if tree_count == 0 {
        return Err(PrepareError::Failed(format!(
            "no Tree= blocks found in {}",
            model_path.display()
        )));
    }

    let resolved_num_class = num_class.unwrap_or(1);
    if resolved_num_class != 1 {
        return Err(PrepareError::Failed(format!(
            "unsupported non-scalar model in {}: num_class={resolved_num_class} (only scalar num_class=1 is supported)",
            model_path.display()
        )));
    }

    let resolved_trees_per_iter = num_tree_per_iteration.unwrap_or(1);
    if resolved_trees_per_iter != 1 {
        return Err(PrepareError::Failed(format!(
            "unsupported multi-output model in {}: num_tree_per_iteration={resolved_trees_per_iter} (only 1 is supported)",
            model_path.display()
        )));
    }

    if let Some(max_idx) = max_feature_idx {
        let model_features = max_idx + 1;
        if model_features != expected_features {
            return Err(PrepareError::Failed(format!(
                "feature count mismatch in {}: header declares {model_features} features (max_feature_idx={max_idx}), expected {expected_features}",
                model_path.display()
            )));
        }
    }

    let resolved_objective = objective.ok_or_else(|| {
        PrepareError::Failed(format!(
            "missing objective header in {} (cannot verify scalar output contract)",
            model_path.display()
        ))
    })?;

    Ok(ValidatedModel {
        objective: resolved_objective,
        content,
    })
}

fn parse_supported_objective(
    value: &str,
    model_path: &Path,
) -> Result<ModelObjective, PrepareError> {
    let mut tokens = value.split_whitespace();
    let name = tokens.next().unwrap_or("");
    match name {
        "regression" => {
            if let Some(extra) = tokens.next() {
                return Err(PrepareError::Failed(format!(
                    "unsupported regression modifier `{extra}` in {}",
                    model_path.display()
                )));
            }
            Ok(ModelObjective::Regression)
        }
        "binary" => {
            for tok in tokens {
                let Some(raw_k) = tok.strip_prefix("sigmoid:") else {
                    return Err(PrepareError::Failed(format!(
                        "unsupported binary objective token `{tok}` in {}",
                        model_path.display()
                    )));
                };
                let k = raw_k.parse::<f64>().map_err(|err| {
                    PrepareError::Failed(format!(
                        "invalid binary sigmoid parameter `{raw_k}` in {}: {err}",
                        model_path.display()
                    ))
                })?;
                if !(k.is_finite() && k > 0.0) {
                    return Err(PrepareError::Failed(format!(
                        "binary sigmoid parameter must be finite and positive in {}, got {k}",
                        model_path.display()
                    )));
                }
            }
            Ok(ModelObjective::Binary)
        }
        other => Err(PrepareError::Failed(format!(
            "unsupported objective `{other}` in {} (only regression and binary are in scope)",
            model_path.display()
        ))),
    }
}

fn validate_rows(rows: &[Vec<f64>], expected_features: usize) -> Result<(), PrepareError> {
    if rows.is_empty() {
        return Err(PrepareError::Failed(
            "cannot prepare baseline with zero evaluation rows".to_string(),
        ));
    }
    if let Some((index, row)) = rows
        .iter()
        .enumerate()
        .find(|(_, r)| r.len() != expected_features)
    {
        return Err(PrepareError::Failed(format!(
            "evaluation row {index} has {} features, expected {expected_features}",
            row.len()
        )));
    }
    Ok(())
}

struct SpinneyAdapter<P> {
    model: P,
    rows: Vec<Vec<f64>>,
}

impl<P: spinney::Predictor> Predictor for SpinneyAdapter<P> {
    fn predict_row(&mut self, row_index: usize) -> f64 {
        self.model
            .predict_raw(&self.rows[row_index])
            .expect("validated row width")
    }
}

fn prepare_spinney<P>(
    baseline: Baseline,
    text: &str,
    rows: &[Vec<f64>],
) -> Result<PreparedBaseline, PrepareError>
where
    P: spinney::Predictor + std::str::FromStr<Err = spinney::Error> + 'static,
{
    let model = text
        .parse::<P>()
        .map_err(|e| PrepareError::Failed(e.to_string()))?;
    Ok(PreparedBaseline {
        predictor: Box::new(SpinneyAdapter {
            model,
            rows: rows.to_vec(),
        }),
        detail: BaselineDetail {
            baseline,
            version: env!("CARGO_PKG_VERSION").to_string(),
            library_path: None,
            settings: "predict_raw, f64".into(),
        },
    })
}

struct GeneratedAdapter {
    raw: spinney_bench_provenance::GeneratedRaw,
    rows: Vec<Vec<f64>>,
}

impl Predictor for GeneratedAdapter {
    fn predict_row(&mut self, row_index: usize) -> f64 {
        (self.raw)(&self.rows[row_index]).expect("validated row width")
    }
}

/// Find the generated case bound to the directory that holds `model_path`.
fn bound_case<'a>(
    cases: &'a [GeneratedCase],
    model_path: &Path,
) -> Result<&'a GeneratedCase, PrepareError> {
    let parent = match model_path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    if parent.is_symlink() {
        return Err(PrepareError::Failed(format!(
            "generated case directory cannot be a symlink: {}",
            parent.display()
        )));
    }
    let dir = fs::canonicalize(parent).map_err(|err| {
        PrepareError::Failed(format!("cannot resolve {}: {err}", parent.display()))
    })?;
    cases
        .iter()
        .find(|case| Path::new(case.case_dir) == dir)
        .ok_or_else(|| {
            PrepareError::Failed(format!(
                "{} is not a case generated for this build; rerun scripts/bench_static.py",
                dir.display()
            ))
        })
}

/// Directory for `lleaves` artifacts. Static studies use only the fresh cache
/// the driver bound to the case, so no case-local native library is loaded.
fn lleaves_cache_dir(
    settings: Option<&str>,
    cases: &[GeneratedCase],
    model_path: &Path,
) -> Result<PathBuf, PrepareError> {
    match settings {
        Some(_) => Ok(PathBuf::from(bound_case(cases, model_path)?.lleaves_cache)),
        None => Ok(model_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(".spinney-lleaves")),
    }
}

/// Resolve the generated raw function before timing. Fail unless `model` is
/// exactly the snapshot generated for this case directory.
fn prepare_generated(
    settings: Option<&str>,
    cases: &[GeneratedCase],
    model_path: &Path,
    model: &[u8],
    rows: &[Vec<f64>],
) -> Result<PreparedBaseline, PrepareError> {
    let settings = settings.ok_or_else(|| {
        PrepareError::Failed(
            "no generated scorers in this build; run scripts/bench_static.py".to_string(),
        )
    })?;
    let case = bound_case(cases, model_path)?;
    if case.model != model {
        return Err(PrepareError::Failed(format!(
            "{} differs from the model generated for this case; rerun scripts/bench_static.py",
            model_path.display()
        )));
    }
    let raw = case.raw;
    if let Some(index) = rows.iter().position(|row| raw(row).is_none()) {
        return Err(PrepareError::Failed(format!(
            "generated scorer rejected the width of evaluation row {index}"
        )));
    }
    Ok(PreparedBaseline {
        predictor: Box::new(GeneratedAdapter {
            raw,
            rows: rows.to_vec(),
        }),
        detail: BaselineDetail {
            baseline: Baseline::Generated,
            version: format!("spinney {} static_trees", env!("CARGO_PKG_VERSION")),
            library_path: None,
            settings: format!("predict_raw, f64, {settings}"),
        },
    })
}

/// Prepare one baseline adapter outside the timed prediction loop.
pub fn prepare_baseline(
    baseline: Baseline,
    model_path: &Path,
    rows: &[Vec<f64>],
    features: usize,
    leaves: usize,
) -> Result<PreparedBaseline, PrepareError> {
    validate_rows(rows, features)?;
    let validated = validate_model_file(model_path, features)?;

    match baseline {
        Baseline::Generated => prepare_generated(
            generated_settings(),
            generated_cases(),
            model_path,
            validated.content.as_bytes(),
            rows,
        ),
        Baseline::Naive => prepare_spinney::<spinney::Naive>(baseline, &validated.content, rows),
        Baseline::Scorer => prepare_spinney::<spinney::Scorer>(baseline, &validated.content, rows),
        Baseline::Ranked => prepare_spinney::<spinney::Ranked>(baseline, &validated.content, rows),
        Baseline::Flat => prepare_spinney::<spinney::Flat>(baseline, &validated.content, rows),
        Baseline::LightGbmCApi => prepare_lightgbm(model_path, rows, features),
        Baseline::Bosk => prepare_bosk(model_path, &validated, rows, features),
        Baseline::Lleaves => prepare_lleaves(model_path, &validated.content, rows, features),
        Baseline::QuickScorerRs => prepare_quickscorer(model_path, rows, features, leaves),
    }
}

/// Verify that a candidate baseline agrees with LightGBM raw-score predictions
/// across all evaluation rows before timing.
pub fn verify_baseline_agreement(
    baseline: Baseline,
    reference_raw: &[f64],
    candidate_raw: &[f64],
) -> Result<AgreementSummary, String> {
    if reference_raw.is_empty() {
        return Err("cannot verify agreement on zero rows".to_string());
    }
    if reference_raw.len() != candidate_raw.len() {
        return Err(format!(
            "prediction count mismatch for {:?}: reference has {}, candidate has {}",
            baseline,
            reference_raw.len(),
            candidate_raw.len()
        ));
    }

    let is_f32 = baseline == Baseline::QuickScorerRs;
    let mut abs_diffs = Vec::with_capacity(reference_raw.len());
    let mut ref_mags = Vec::with_capacity(reference_raw.len());
    let mut max_abs_diff = 0.0_f64;
    let mut f32_divergent_rows = 0usize;

    for (row_idx, (&reference, &candidate)) in
        reference_raw.iter().zip(candidate_raw.iter()).enumerate()
    {
        if !reference.is_finite() || !candidate.is_finite() {
            return Err(format!(
                "non-finite prediction on row {row_idx} for {:?}: reference={reference}, candidate={candidate}",
                baseline
            ));
        }

        let exact = baseline == Baseline::Generated || crate::support::ENGINES.contains(&baseline);
        if exact && reference.to_bits() != candidate.to_bits() {
            return Err(format!(
                "{baseline:?} raw score mismatch on row {row_idx}: expected {reference}, got {candidate}"
            ));
        }
        let abs_diff = (candidate - reference).abs();
        let denom = reference.abs().max(1.0);

        abs_diffs.push(abs_diff);
        ref_mags.push(reference.abs());

        if abs_diff > max_abs_diff {
            max_abs_diff = abs_diff;
        }

        if is_f32 {
            // Track rows exceeding the mixed tolerance (1e-3 * max(|ref|, 1.0)).
            if abs_diff > QUICKSCORER_ROW_MIXED_TOL * denom {
                f32_divergent_rows += 1;
            }
        } else {
            let tol = F64_AGREEMENT_MIXED_TOL * denom;
            if abs_diff > tol {
                return Err(format!(
                    "prediction mismatch for {:?} on row {row_idx}: reference={reference}, candidate={candidate}, abs_diff={abs_diff:.3e} > tol={tol:.3e}",
                    baseline
                ));
            }
        }
    }

    abs_diffs.sort_by(f64::total_cmp);
    ref_mags.sort_by(f64::total_cmp);
    let median = |sorted: &[f64]| {
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            sorted[mid - 1].midpoint(sorted[mid])
        }
    };
    let median_abs_diff = median(&abs_diffs);
    let median_ref_mag = median(&ref_mags).max(1.0);

    if is_f32 {
        // quickscorer-rs uses f32 inputs, thresholds and leaf values. Enforce a
        // tight median mixed tolerance and a small fixed cap on rows exceeding
        // the per-row mixed tolerance (1e-3 * max(|ref|, 1.0)).
        let median_tol = QUICKSCORER_MEDIAN_MIXED_TOL * median_ref_mag;
        if median_abs_diff > median_tol {
            return Err(format!(
                "systematic prediction mismatch for QuickScorerRs (f32): median_abs_diff={median_abs_diff:.3e} > tol={median_tol:.3e} (max_abs_diff={max_abs_diff:.3e})"
            ));
        }
        if f32_divergent_rows > QUICKSCORER_MAX_DIVERGENT_ROWS {
            return Err(format!(
                "excessive f32 divergence for QuickScorerRs: {f32_divergent_rows}/{} rows exceeded mixed tolerance 1e-3 * max(|ref|, 1.0) (cap={QUICKSCORER_MAX_DIVERGENT_ROWS}, max_abs_diff={max_abs_diff:.3e})",
                reference_raw.len()
            ));
        }
    }

    Ok(AgreementSummary {
        rows_checked: reference_raw.len(),
        max_abs_diff,
        f32_divergent_rows,
    })
}

fn normalize_bosk_raw_model_text(content: &str) -> String {
    let mut out = String::with_capacity(content.len());
    let mut in_trees = false;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("Tree=") {
            in_trees = true;
        }
        if !in_trees && trimmed.starts_with("objective=") {
            out.push_str("objective=regression\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

struct BoskAdapter {
    model: LgbModel,
    rows: Vec<Vec<f64>>,
}

impl Predictor for BoskAdapter {
    fn predict_row(&mut self, row_index: usize) -> f64 {
        self.model
            .predict(&self.rows[row_index])
            .expect("bosk row feature count validated during preparation")
    }
}

fn prepare_bosk(
    model_path: &Path,
    validated: &ValidatedModel,
    rows: &[Vec<f64>],
    features: usize,
) -> Result<PreparedBaseline, PrepareError> {
    let model = match validated.objective {
        ModelObjective::Regression => LgbModel::parse(&validated.content).map_err(|err| {
            PrepareError::Failed(format!(
                "bosk failed to parse {}: {err}",
                model_path.display()
            ))
        })?,
        ModelObjective::Binary => {
            // bosk 0.1.0 exposes only transformed output (no raw-score API).
            // Normalizing the header objective line to `regression` keeps every
            // tree, split, threshold and leaf identical while disabling the
            // trailing sigmoid so all four baselines measure raw-score traversal.
            let raw_text = normalize_bosk_raw_model_text(&validated.content);
            LgbModel::parse(&raw_text).map_err(|err| {
                PrepareError::Failed(format!(
                    "bosk failed to parse raw-normalized {}: {err}",
                    model_path.display()
                ))
            })?
        }
    };

    let expected = model.num_features();
    if expected != features {
        return Err(PrepareError::Failed(format!(
            "bosk feature count mismatch for {}: model expects {expected}, case has {features}",
            model_path.display()
        )));
    }

    let detail = BaselineDetail {
        baseline: Baseline::Bosk,
        version: spinney_bench_provenance::BOSK_VERSION.to_string(),
        library_path: None,
        settings: "default-features=false, raw_score via identity objective (binary header normalized to objective=regression because bosk 0.1.0 has no predict_raw API)".to_string(),
    };

    Ok(PreparedBaseline {
        predictor: Box::new(BoskAdapter {
            model,
            rows: rows.to_vec(),
        }),
        detail,
    })
}

struct QuickScorerAdapter {
    scorer: QuickScorer,
    rows_f32: Vec<Vec<f32>>,
}

impl Predictor for QuickScorerAdapter {
    fn predict_row(&mut self, row_index: usize) -> f64 {
        self.scorer.score_fast(&self.rows_f32[row_index])
    }
}

fn prepare_quickscorer(
    model_path: &Path,
    rows: &[Vec<f64>],
    features: usize,
    leaves: usize,
) -> Result<PreparedBaseline, PrepareError> {
    if leaves > QUICKSCORER_LEAF_LIMIT {
        return Err(PrepareError::Failed(format!(
            "quickscorer-rs supports at most {QUICKSCORER_LEAF_LIMIT} leaves per tree, got {leaves}"
        )));
    }

    let scorer = QuickScorer::from_model_file(model_path).map_err(|err| {
        PrepareError::Failed(format!(
            "quickscorer-rs failed to load {}: {err}",
            model_path.display()
        ))
    })?;
    let required_features = scorer.n_features();
    if required_features > features {
        return Err(PrepareError::Failed(format!(
            "quickscorer-rs model {} requires {required_features} features, case provides {features}",
            model_path.display()
        )));
    }

    // quickscorer-rs operates on f32 feature slices; convert rows outside the timing loop
    // so the timed kernel reflects scorer execution rather than input conversion.
    let mut rows_f32 = Vec::with_capacity(rows.len());
    for row in rows {
        rows_f32.push(row.iter().map(|&value| value as f32).collect());
    }

    let detail = BaselineDetail {
        baseline: Baseline::QuickScorerRs,
        version: spinney_bench_provenance::QUICKSCORER_VERSION.to_string(),
        library_path: None,
        settings: format!(
            "score_fast, raw_score, f32 inputs/thresholds/leaves, max_leaves={QUICKSCORER_LEAF_LIMIT}"
        ),
    };

    Ok(PreparedBaseline {
        predictor: Box::new(QuickScorerAdapter { scorer, rows_f32 }),
        detail,
    })
}

/// Compute a deterministic 128-bit fingerprint (as 32 lowercase hex digits)
/// over `model.txt` contents and compile-settings metadata for cache keying.
pub(crate) fn cache_fingerprint_hex(model_bytes: &[u8], settings_key: &str) -> String {
    let h1 = fnv1a_64(0xcbf2_9ce4_8422_2325, model_bytes, settings_key.as_bytes());
    let h2 = fnv1a_64(0xaf63_dc4c_8601_ec8c, settings_key.as_bytes(), model_bytes);
    format!("{h1:016x}{h2:016x}")
}

fn fnv1a_64(seed: u64, first: &[u8], second: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = seed;
    for &byte in first {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(PRIME);
    for &byte in second {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[cfg(unix)]
pub(crate) mod unix_ffi {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::fs;
    use std::io;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::{BaselineDetail, Predictor, PrepareError, PreparedBaseline, cache_fingerprint_hex};
    use crate::support::Baseline;

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_LOCAL: c_int = 4;
    #[cfg(not(target_os = "macos"))]
    const RTLD_LOCAL: c_int = 0;

    /// LightGBM `C_API_PREDICT_RAW_SCORE` from `include/LightGBM/c_api.h`.
    pub(crate) const C_API_PREDICT_RAW_SCORE: c_int = 1;
    /// LightGBM `C_API_DTYPE_FLOAT64` from `include/LightGBM/c_api.h`.
    pub(crate) const C_API_DTYPE_FLOAT64: c_int = 1;

    const LLEAVES_FBLOCKSIZE: usize = 34;
    // The large LLVM code model emits absolute relocations on Linux Arm64
    // that cannot be linked into the shared library used by this adapter.
    // Only the bounded hardware suite opts into the small code model.
    const LLEAVES_FCODEMODEL: &str = if option_env!("SPINNEY_LLEAVES_SMALL_MODEL").is_some() {
        "small"
    } else {
        "large"
    };
    const LLEAVES_FINLINE: bool = true;
    const LLEAVES_USE_FP64: bool = true;
    const LLEAVES_RAW_SCORE: bool = true;

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    pub(crate) struct DynamicLibrary {
        handle: *mut c_void,
        loaded_path: String,
    }

    impl DynamicLibrary {
        pub(crate) fn open(path: &str) -> Result<Self, String> {
            let c_path = CString::new(path)
                .map_err(|_| format!("library path contains interior NUL byte: {path}"))?;
            // SAFETY: `c_path` is a valid NUL-terminated C string; RTLD flags are valid for the platform.
            let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                return Err(format!("dlopen({path}) failed: {}", last_dlerror()));
            }
            let loaded_path = Path::new(path)
                .canonicalize()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| path.to_string());
            Ok(Self {
                handle,
                loaded_path,
            })
        }

        pub(crate) fn symbol(&self, name: &str) -> Result<*mut c_void, String> {
            let c_name = CString::new(name)
                .map_err(|_| format!("symbol name contains interior NUL byte: {name}"))?;
            // SAFETY: `self.handle` is a live dlopen handle and `c_name` is NUL-terminated.
            let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
            if ptr.is_null() {
                return Err(format!("dlsym({name}) failed: {}", last_dlerror()));
            }
            Ok(ptr)
        }

        pub(crate) fn loaded_path(&self) -> &str {
            &self.loaded_path
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` was returned by `dlopen` and is closed once on drop.
                let _ = unsafe { dlclose(self.handle) };
            }
        }
    }

    fn last_dlerror() -> String {
        // SAFETY: `dlerror` returns either NULL or a NUL-terminated C string owned by the loader.
        let ptr = unsafe { dlerror() };
        if ptr.is_null() {
            "unknown loader error".to_string()
        } else {
            // SAFETY: `ptr` is non-null and NUL-terminated per POSIX `dlerror`.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    type BoosterHandle = *mut c_void;
    type FastConfigHandle = *mut c_void;

    type CreateFromModelFileFn =
        unsafe extern "C" fn(*const c_char, *mut c_int, *mut BoosterHandle) -> c_int;
    type GetNumClassesFn = unsafe extern "C" fn(BoosterHandle, *mut c_int) -> c_int;
    type GetNumFeatureFn = unsafe extern "C" fn(BoosterHandle, *mut c_int) -> c_int;
    type BoosterFreeFn = unsafe extern "C" fn(BoosterHandle) -> c_int;
    type FastInitFn = unsafe extern "C" fn(
        BoosterHandle,
        c_int,
        c_int,
        c_int,
        c_int,
        i32,
        *const c_char,
        *mut FastConfigHandle,
    ) -> c_int;
    type FastPredictFn =
        unsafe extern "C" fn(FastConfigHandle, *const c_void, *mut i64, *mut f64) -> c_int;
    type FastConfigFreeFn = unsafe extern "C" fn(FastConfigHandle) -> c_int;
    type GetLastErrorFn = unsafe extern "C" fn() -> *const c_char;

    struct LightGbmAdapter {
        _lib: DynamicLibrary,
        booster: BoosterHandle,
        fast_config: FastConfigHandle,
        predict_fast: FastPredictFn,
        free_fast_config: FastConfigFreeFn,
        free_booster: BoosterFreeFn,
        rows: Vec<Vec<f64>>,
    }

    impl Drop for LightGbmAdapter {
        fn drop(&mut self) {
            if !self.fast_config.is_null() {
                // SAFETY: `fast_config` was created by `LGBM_BoosterPredictForMatSingleRowFastInit`.
                let _ = unsafe { (self.free_fast_config)(self.fast_config) };
            }
            if !self.booster.is_null() {
                // SAFETY: `booster` was created by `LGBM_BoosterCreateFromModelfile`.
                let _ = unsafe { (self.free_booster)(self.booster) };
            }
        }
    }

    impl Predictor for LightGbmAdapter {
        fn predict_row(&mut self, row_index: usize) -> f64 {
            let row = &self.rows[row_index];
            let mut out_len: i64 = 0;
            let mut out_val: f64 = 0.0;
            // SAFETY: `fast_config` is initialized for `C_API_DTYPE_FLOAT64` with `row.len()`
            // columns on a validated `num_classes == 1` scalar booster, so `out_val` provides
            // sufficient writable storage for the single scalar raw score.
            let status = unsafe {
                (self.predict_fast)(
                    self.fast_config,
                    row.as_ptr().cast::<c_void>(),
                    &mut out_len,
                    &mut out_val,
                )
            };
            assert_eq!(status, 0, "LGBM_BoosterPredictForMatSingleRowFast failed");
            assert_eq!(
                out_len, 1,
                "expected scalar LightGBM output (out_len=1), got {out_len}"
            );
            out_val
        }
    }

    fn lightgbm_error(get_last_error: GetLastErrorFn) -> String {
        // SAFETY: `LGBM_GetLastError` returns a static NUL-terminated error string.
        let ptr = unsafe { get_last_error() };
        if ptr.is_null() {
            "unknown LightGBM C API error".to_string()
        } else {
            // SAFETY: `ptr` is non-null and NUL-terminated.
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    struct PythonLightGbmInfo {
        version: String,
        lib_path: String,
    }

    fn find_python_lightgbm_info() -> Option<PythonLightGbmInfo> {
        let python = std::env::var("SPINNEY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let probe = "import lightgbm, lightgbm.libpath as lp; fn = getattr(lp, 'find_lib_path', None) or getattr(lp, '_find_lib_path'); print(lightgbm.__version__); print(fn()[0])";
        let output = Command::new(python).args(["-c", probe]).output().ok()?;
        if !output.status.success() {
            return None;
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut lines = stdout.lines().map(str::trim).filter(|s| !s.is_empty());
        let version = lines.next()?.to_string();
        let lib_path = lines.next()?.to_string();
        Some(PythonLightGbmInfo { version, lib_path })
    }

    fn open_lightgbm_library() -> Result<(DynamicLibrary, String), PrepareError> {
        let py_info = find_python_lightgbm_info();
        let mut candidates: Vec<(String, String)> = Vec::new();
        if let Ok(explicit) = std::env::var("SPINNEY_LIGHTGBM_LIB") {
            if !explicit.trim().is_empty() {
                let ver = match &py_info {
                    Some(info) if info.lib_path == explicit => info.version.clone(),
                    _ => "unknown (SPINNEY_LIGHTGBM_LIB)".to_string(),
                };
                candidates.push((explicit, ver));
            }
        }
        if let Some(info) = py_info {
            candidates.push((info.lib_path, info.version));
        }

        #[cfg(target_os = "macos")]
        {
            candidates.push((
                "lib_lightgbm.dylib".to_string(),
                "unknown (system library)".to_string(),
            ));
            candidates.push((
                "/opt/homebrew/lib/lib_lightgbm.dylib".to_string(),
                "unknown (homebrew library)".to_string(),
            ));
            candidates.push((
                "/usr/local/lib/lib_lightgbm.dylib".to_string(),
                "unknown (system library)".to_string(),
            ));
        }
        #[cfg(not(target_os = "macos"))]
        {
            candidates.push((
                "lib_lightgbm.so".to_string(),
                "unknown (system library)".to_string(),
            ));
            candidates.push((
                "/usr/local/lib/lib_lightgbm.so".to_string(),
                "unknown (system library)".to_string(),
            ));
            candidates.push((
                "/usr/lib/lib_lightgbm.so".to_string(),
                "unknown (system library)".to_string(),
            ));
        }

        let mut errors = Vec::new();
        for (candidate, version) in &candidates {
            match DynamicLibrary::open(candidate) {
                Ok(lib) => return Ok((lib, version.clone())),
                Err(err) => errors.push(err),
            }
        }

        Err(PrepareError::PrerequisiteUnavailable(format!(
            "missing LightGBM C library (lib_lightgbm). Set SPINNEY_LIGHTGBM_LIB or install LightGBM. Tried: {}",
            errors.join("; ")
        )))
    }

    pub(crate) fn prepare_lightgbm_from_library(
        lib: DynamicLibrary,
        version: String,
        model_path: &Path,
        rows: &[Vec<f64>],
        features: usize,
    ) -> Result<PreparedBaseline, PrepareError> {
        // SAFETY: Symbol signatures match LightGBM's `include/LightGBM/c_api.h`.
        let create_from_file: CreateFromModelFileFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterCreateFromModelfile")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let get_num_classes: GetNumClassesFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterGetNumClasses")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let get_num_feature: GetNumFeatureFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterGetNumFeature")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let free_booster: BoosterFreeFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterFree")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let fast_init: FastInitFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterPredictForMatSingleRowFastInit")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let predict_fast: FastPredictFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_BoosterPredictForMatSingleRowFast")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let free_fast_config: FastConfigFreeFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_FastConfigFree")
                    .map_err(PrepareError::Failed)?,
            )
        };
        // SAFETY: Symbol signature matches LightGBM's `include/LightGBM/c_api.h`.
        let get_last_error: GetLastErrorFn = unsafe {
            std::mem::transmute(
                lib.symbol("LGBM_GetLastError")
                    .map_err(PrepareError::Failed)?,
            )
        };

        let path_str = model_path.to_str().ok_or_else(|| {
            PrepareError::Failed(format!("non-UTF-8 model path: {}", model_path.display()))
        })?;
        let c_path = CString::new(path_str).map_err(|_| {
            PrepareError::Failed(format!("model path contains interior NUL byte: {path_str}"))
        })?;
        let c_params = CString::new("num_threads=1").expect("static string without NUL");

        let mut num_iterations: c_int = 0;
        let mut booster: BoosterHandle = std::ptr::null_mut();
        // SAFETY: `c_path` is NUL-terminated and out pointers are valid stack locals.
        let status =
            unsafe { create_from_file(c_path.as_ptr(), &mut num_iterations, &mut booster) };
        if status != 0 || booster.is_null() {
            return Err(PrepareError::Failed(format!(
                "LGBM_BoosterCreateFromModelfile({}) failed: {}",
                model_path.display(),
                lightgbm_error(get_last_error)
            )));
        }

        let mut num_classes: c_int = 0;
        // SAFETY: `booster` is a valid BoosterHandle and `num_classes` is a valid stack local.
        let status = unsafe { get_num_classes(booster, &mut num_classes) };
        if status != 0 || num_classes != 1 {
            let detail = if status != 0 {
                lightgbm_error(get_last_error)
            } else {
                format!("expected scalar model with num_classes=1, got num_classes={num_classes}")
            };
            // SAFETY: `booster` was allocated above and must be freed on error.
            let _ = unsafe { free_booster(booster) };
            return Err(PrepareError::Failed(format!(
                "LGBM_BoosterGetNumClasses check failed: {detail}"
            )));
        }

        let mut model_features: c_int = 0;
        // SAFETY: `booster` is a valid BoosterHandle and `model_features` is a valid stack local.
        let status = unsafe { get_num_feature(booster, &mut model_features) };
        let expected_ncol = i32::try_from(features).map_err(|_| {
            PrepareError::Failed(format!("feature count exceeds i32::MAX: {features}"))
        })?;
        if status != 0 || model_features != expected_ncol {
            let detail = if status != 0 {
                lightgbm_error(get_last_error)
            } else {
                format!(
                    "LightGBM model reports {model_features} features, expected {expected_ncol}"
                )
            };
            // SAFETY: `booster` was allocated above and must be freed on error.
            let _ = unsafe { free_booster(booster) };
            return Err(PrepareError::Failed(format!(
                "LGBM_BoosterGetNumFeature check failed: {detail}"
            )));
        }

        let mut fast_config: FastConfigHandle = std::ptr::null_mut();
        // SAFETY: `booster` is a valid BoosterHandle and `c_params` is NUL-terminated.
        let status = unsafe {
            fast_init(
                booster,
                C_API_PREDICT_RAW_SCORE,
                0,
                -1,
                C_API_DTYPE_FLOAT64,
                expected_ncol,
                c_params.as_ptr(),
                &mut fast_config,
            )
        };
        if status != 0 || fast_config.is_null() {
            // SAFETY: `booster` was allocated above and must be freed on error.
            let _ = unsafe { free_booster(booster) };
            return Err(PrepareError::Failed(format!(
                "LGBM_BoosterPredictForMatSingleRowFastInit failed: {}",
                lightgbm_error(get_last_error)
            )));
        }

        let detail = BaselineDetail {
            baseline: Baseline::LightGbmCApi,
            version,
            library_path: Some(lib.loaded_path().to_string()),
            settings: "C_API_PREDICT_RAW_SCORE, C_API_DTYPE_FLOAT64, num_threads=1, SingleRowFast"
                .to_string(),
        };

        Ok(PreparedBaseline {
            predictor: Box::new(LightGbmAdapter {
                _lib: lib,
                booster,
                fast_config,
                predict_fast,
                free_fast_config,
                free_booster,
                rows: rows.to_vec(),
            }),
            detail,
        })
    }

    pub fn prepare_lightgbm(
        model_path: &Path,
        rows: &[Vec<f64>],
        features: usize,
    ) -> Result<PreparedBaseline, PrepareError> {
        let (lib, version) = open_lightgbm_library()?;
        prepare_lightgbm_from_library(lib, version, model_path, rows, features)
    }

    type LleavesForestRootFn = unsafe extern "C" fn(*const f64, *mut f64, c_int, c_int);

    struct LleavesAdapter {
        _lib: DynamicLibrary,
        forest_root: LleavesForestRootFn,
        rows: Vec<Vec<f64>>,
    }

    impl Predictor for LleavesAdapter {
        fn predict_row(&mut self, row_index: usize) -> f64 {
            let row = &self.rows[row_index];
            let mut out = 0.0_f64;
            // SAFETY: `forest_root` was compiled with `use_fp64=True` for a validated scalar
            // (`n_classes == 1`) model with `row.len()` features; `(0, 1)` predicts one row
            // into the writable scalar `out`.
            unsafe {
                (self.forest_root)(row.as_ptr(), &mut out, 0, 1);
            }
            out
        }
    }

    #[derive(Clone, Debug)]
    struct LleavesEnvInfo {
        lleaves_version: String,
        llvmlite_version: String,
        target_triple: String,
        host_cpu: String,
        cc: String,
    }

    fn probe_lleaves_env() -> Result<LleavesEnvInfo, PrepareError> {
        let python = std::env::var("SPINNEY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let script = "import importlib.metadata as md, lleaves, llvmlite.binding as llvm; print(md.version('lleaves')); print(md.version('llvmlite')); print(llvm.get_process_triple()); print(llvm.get_host_cpu_name()); print(llvm.get_host_cpu_features().flatten())";
        let output = Command::new(&python)
            .args(["-c", script])
            .output()
            .map_err(|err| {
                PrepareError::PrerequisiteUnavailable(format!(
                    "failed to invoke {python} to inspect lleaves (install lleaves or set SPINNEY_PYTHON): {err}"
                ))
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(PrepareError::PrerequisiteUnavailable(format!(
                "missing or failing lleaves prerequisite via {python}: {stderr}"
            )));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let lines: Vec<&str> = stdout.lines().map(str::trim).collect();
        if lines.len() < 5 {
            return Err(PrepareError::Failed(format!(
                "unexpected lleaves environment probe output: {stdout}"
            )));
        }
        Ok(LleavesEnvInfo {
            lleaves_version: lines[0].to_string(),
            llvmlite_version: lines[1].to_string(),
            target_triple: lines[2].to_string(),
            host_cpu: format!("{} features={}", lines[3], lines[4]),
            cc,
        })
    }

    pub(crate) fn lleaves_settings_key(env: &str) -> String {
        format!(
            "raw_score={LLEAVES_RAW_SCORE};use_fp64={LLEAVES_USE_FP64};fblocksize={LLEAVES_FBLOCKSIZE};fcodemodel={LLEAVES_FCODEMODEL};finline={LLEAVES_FINLINE};{env}"
        )
    }

    pub(crate) fn lleaves_artifact_paths(
        model_path: &Path,
        model_bytes: &[u8],
        settings_key: &str,
    ) -> (PathBuf, PathBuf) {
        let dir = model_path.parent().unwrap_or_else(|| Path::new("."));
        let fp = cache_fingerprint_hex(model_bytes, settings_key);
        let obj_path = dir.join(format!("lleaves-{fp}.o"));
        #[cfg(target_os = "macos")]
        let lib_ext = "dylib";
        #[cfg(not(target_os = "macos"))]
        let lib_ext = "so";
        let lib_path = dir.join(format!("lleaves-{fp}.{lib_ext}"));
        (obj_path, lib_path)
    }

    pub(crate) fn cleanup_stale_lleaves_artifacts(dir: &Path, keep_obj: &Path, keep_lib: &Path) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            // Only the private cache owns the legacy unkeyed library.
            let is_lleaves_artifact = name == "lleaves.dylib"
                || name
                    .strip_prefix("lleaves-")
                    .and_then(|tail| tail.split_once('.'))
                    .is_some_and(|(key, ext)| {
                        key.len() == 32
                            && key.bytes().all(|c| c.is_ascii_hexdigit())
                            && matches!(ext, "o" | "so" | "dylib")
                    });
            if is_lleaves_artifact && path != keep_obj && path != keep_lib {
                let _ = fs::remove_file(path);
            }
        }
    }

    fn compile_lleaves_shared_lib(
        model_path: &Path,
        obj_path: &Path,
        lib_path: &Path,
        expected_features: usize,
        env_info: &LleavesEnvInfo,
    ) -> Result<(), PrepareError> {
        // Never allow lleaves to silently reuse a pre-existing object file on recompile.
        if obj_path.exists() {
            let _ = fs::remove_file(obj_path);
        }

        let python = std::env::var("SPINNEY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let script = concat!(
            "import sys, lleaves; ",
            "m = lleaves.Model(model_file=sys.argv[1]); ",
            "expected_feat = int(sys.argv[3]); ",
            "assert m.num_model_per_iteration() == 1, f'unsupported num_classes={m.num_model_per_iteration()}'; ",
            "assert m.num_feature() == expected_feat, f'feature mismatch: model={m.num_feature()}, expected={expected_feat}'; ",
            "m.compile(cache=sys.argv[2], raw_score=True, use_fp64=True, fblocksize=34, fcodemodel=sys.argv[4], finline=True)"
        );
        let py_output = Command::new(&python)
            .args([
                "-c",
                script,
                &model_path.to_string_lossy(),
                &obj_path.to_string_lossy(),
                &expected_features.to_string(),
                LLEAVES_FCODEMODEL,
            ])
            .output()
            .map_err(|err| {
                let msg = format!(
                    "failed to invoke {python} to compile lleaves model (install lleaves or set SPINNEY_PYTHON): {err}"
                );
                if err.kind() == io::ErrorKind::NotFound {
                    PrepareError::PrerequisiteUnavailable(msg)
                } else {
                    PrepareError::Failed(msg)
                }
            })?;
        if !py_output.status.success() {
            let stderr = String::from_utf8_lossy(&py_output.stderr)
                .trim()
                .to_string();
            return Err(PrepareError::Failed(format!(
                "lleaves compilation failed for {}: {stderr}",
                model_path.display()
            )));
        }

        // A killed linker must never leave a partial library at the cache key.
        let pending = lib_path.with_extension(format!("{}.tmp", std::process::id()));
        let link_output = Command::new(&env_info.cc)
            .args([
                "-shared",
                "-o",
                &pending.to_string_lossy(),
                &obj_path.to_string_lossy(),
                "-lm",
            ])
            .output()
            .map_err(|err| {
                let msg = format!(
                    "failed to invoke C linker {} for lleaves object: {err}",
                    env_info.cc
                );
                if err.kind() == io::ErrorKind::NotFound {
                    PrepareError::PrerequisiteUnavailable(msg)
                } else {
                    PrepareError::Failed(msg)
                }
            })?;
        if !link_output.status.success() {
            let _ = fs::remove_file(&pending);
            let stderr = String::from_utf8_lossy(&link_output.stderr)
                .trim()
                .to_string();
            return Err(PrepareError::Failed(format!(
                "linking lleaves shared library {} failed: {stderr}",
                lib_path.display()
            )));
        }

        fs::rename(&pending, lib_path).map_err(|err| {
            let _ = fs::remove_file(&pending);
            PrepareError::Failed(format!("cannot publish {}: {err}", lib_path.display()))
        })
    }

    pub(crate) fn prepare_lleaves_from_library(
        lib: DynamicLibrary,
        version: String,
        settings: String,
        rows: &[Vec<f64>],
    ) -> Result<PreparedBaseline, PrepareError> {
        // SAFETY: `lleaves` exports `void forest_root(const double*, double*, int, int)`.
        let forest_root: LleavesForestRootFn = unsafe {
            std::mem::transmute(lib.symbol("forest_root").map_err(PrepareError::Failed)?)
        };

        let detail = BaselineDetail {
            baseline: Baseline::Lleaves,
            version,
            library_path: Some(lib.loaded_path().to_string()),
            settings,
        };

        Ok(PreparedBaseline {
            predictor: Box::new(LleavesAdapter {
                _lib: lib,
                forest_root,
                rows: rows.to_vec(),
            }),
            detail,
        })
    }

    pub fn prepare_lleaves(
        model_path: &Path,
        model_content: &str,
        rows: &[Vec<f64>],
        features: usize,
    ) -> Result<PreparedBaseline, PrepareError> {
        let env_info = probe_lleaves_env()?;
        let env_key = format!(
            "lleaves={};llvmlite={};triple={};cpu={};cc={}",
            env_info.lleaves_version,
            env_info.llvmlite_version,
            env_info.target_triple,
            env_info.host_cpu,
            env_info.cc
        );
        let settings_key = lleaves_settings_key(&env_key);
        let dir = super::lleaves_cache_dir(
            super::generated_settings(),
            super::generated_cases(),
            model_path,
        )?;
        let (obj_path, lib_path) = lleaves_artifact_paths(
            &dir.join("model.txt"),
            model_content.as_bytes(),
            &settings_key,
        );
        fs::create_dir_all(&dir).map_err(|err| {
            PrepareError::Failed(format!("cannot create {}: {err}", dir.display()))
        })?;
        cleanup_stale_lleaves_artifacts(&dir, &obj_path, &lib_path);

        if !lib_path.exists() {
            compile_lleaves_shared_lib(model_path, &obj_path, &lib_path, features, &env_info)?;
        }

        let path_str = lib_path.to_str().ok_or_else(|| {
            PrepareError::Failed(format!(
                "non-UTF-8 lleaves library path: {}",
                lib_path.display()
            ))
        })?;
        let lib = DynamicLibrary::open(path_str).map_err(PrepareError::Failed)?;
        let version = format!(
            "lleaves {} (llvmlite {})",
            env_info.lleaves_version, env_info.llvmlite_version
        );
        let settings = format!(
            "raw_score={LLEAVES_RAW_SCORE}, use_fp64={LLEAVES_USE_FP64}, fblocksize={LLEAVES_FBLOCKSIZE}, fcodemodel={LLEAVES_FCODEMODEL}, finline={LLEAVES_FINLINE}, triple={}, cpu={}, linker={} (-shared -lm)",
            env_info.target_triple, env_info.host_cpu, env_info.cc
        );

        prepare_lleaves_from_library(lib, version, settings, rows)
    }
}

#[cfg(unix)]
use unix_ffi::{prepare_lightgbm, prepare_lleaves};

#[cfg(not(unix))]
fn prepare_lightgbm(
    _model_path: &Path,
    _rows: &[Vec<f64>],
    _features: usize,
) -> Result<PreparedBaseline, PrepareError> {
    Err(PrepareError::PrerequisiteUnavailable(
        "LightGBM C API dynamic loading is supported on Unix targets only".to_string(),
    ))
}

#[cfg(not(unix))]
fn prepare_lleaves(
    _model_path: &Path,
    _model_content: &str,
    _rows: &[Vec<f64>],
    _features: usize,
) -> Result<PreparedBaseline, PrepareError> {
    Err(PrepareError::PrerequisiteUnavailable(
        "lleaves shared library loading is supported on Unix targets only".to_string(),
    ))
}

// The `baselines` bench (harness = false) compiles this module without running it.
#[cfg(test)]
#[allow(dead_code)]
mod static_tests {
    use super::*;

    fn left(_row: &[f64]) -> Option<f64> {
        Some(1.0)
    }

    fn leak(path: &Path) -> &'static str {
        Box::leak(path.to_str().unwrap().to_owned().into_boxed_str())
    }

    /// Two bound cases, `a` and `b`, with distinct models and private caches.
    fn fixture(name: &str) -> (PathBuf, Vec<GeneratedCase>) {
        let root =
            std::env::temp_dir().join(format!("spinney-static-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cases = ["a", "b"].map(|case| {
            let dir = root.join(case);
            fs::create_dir_all(&dir).unwrap();
            let model: &'static [u8] = Box::leak(format!("model {case}").into_bytes().into());
            fs::write(dir.join("model.txt"), model).unwrap();
            GeneratedCase {
                case_dir: leak(&fs::canonicalize(&dir).unwrap()),
                model,
                lleaves_cache: leak(&root.join("private").join(case)),
                raw: left,
            }
        });
        (root, cases.into())
    }

    #[test]
    fn generated_scorer_is_bound_to_its_case_directory() {
        let (root, cases) = fixture("swap");
        let rows = [vec![0.0]];
        let a = root.join("a/model.txt");
        let ready = prepare_generated(Some("s"), &cases, &a, cases[0].model, &rows);
        assert!(ready.is_ok());
        // Case b's registered model placed in case a must not resolve.
        fs::write(&a, cases[1].model).unwrap();
        assert!(prepare_generated(Some("s"), &cases, &a, cases[1].model, &rows).is_err());
        let other = root.join("c");
        fs::create_dir_all(&other).unwrap();
        let c = other.join("model.txt");
        assert!(prepare_generated(Some("s"), &cases, &c, cases[0].model, &rows).is_err());
        assert!(prepare_generated(None, &cases, &a, cases[0].model, &rows).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_to_another_generated_case_cannot_replace_a_case() {
        let (root, cases) = fixture("alias");
        let a = root.join("a");
        fs::rename(&a, root.join("original")).unwrap();
        std::os::unix::fs::symlink(root.join("b"), &a).unwrap();
        assert!(bound_case(&cases, &a.join("model.txt")).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn static_studies_never_use_case_local_lleaves_artifacts() {
        let (root, cases) = fixture("cache");
        let model = root.join("b/model.txt");
        let local = root.join("b/.spinney-lleaves");
        fs::create_dir_all(&local).unwrap();
        fs::write(local.join("lleaves-planted.dylib"), b"not trusted").unwrap();
        assert_eq!(lleaves_cache_dir(None, &cases, &model).unwrap(), local);
        let private = lleaves_cache_dir(Some("s"), &cases, &model).unwrap();
        assert_eq!(private, root.join("private/b"));
        assert!(!private.starts_with(root.join("b")));
        let unknown = root.join("model.txt");
        assert!(lleaves_cache_dir(Some("s"), &cases, &unknown).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
