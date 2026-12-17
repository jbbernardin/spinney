use std::iter::Peekable;

use crate::model::{Child, MissingType, Model, Objective, ParseError, Split, Tree};

struct LineIter<'a> {
    source: &'a str,
    offset: usize,
}

impl<'a> LineIter<'a> {
    fn new(source: &'a str) -> Self {
        Self { source, offset: 0 }
    }
}

impl<'a> Iterator for LineIter<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.source.len() {
            return None;
        }
        let start = self.offset;
        let rest = &self.source[start..];
        match rest.find('\n') {
            Some(nl) => {
                self.offset = start + nl + 1;
                let line = rest[..nl].strip_suffix('\r').unwrap_or(&rest[..nl]);
                Some((start, line))
            }
            None => {
                self.offset = self.source.len();
                Some((start, rest))
            }
        }
    }
}

const CATEGORICAL_MASK: u8 = 1 << 0;
const DEFAULT_LEFT_MASK: u8 = 1 << 1;
const MISSING_TYPE_SHIFT: u8 = 2;
const MISSING_TYPE_MASK: u8 = 0b11;
const DEFINED_DECISION_BITS: u8 = 0b1111;

struct Header {
    feature_names: Vec<String>,
    objective: Objective,
    tree_sizes: Option<Vec<usize>>,
}

#[derive(Default)]
struct RawTree<'a> {
    num_leaves: Option<&'a str>,
    num_cat: Option<&'a str>,
    is_linear: Option<&'a str>,
    split_feature: Option<&'a str>,
    threshold: Option<&'a str>,
    decision_type: Option<&'a str>,
    left_child: Option<&'a str>,
    right_child: Option<&'a str>,
    leaf_value: Option<&'a str>,
    shrinkage: Option<&'a str>,
}

pub(crate) fn parse_model(text: &str) -> Result<Model, ParseError> {
    if text.trim().is_empty() {
        return Err(ParseError::Invalid(
            "empty input: expected LightGBM text model starting with 'tree' header".into(),
        ));
    }

    let mut lines = LineIter::new(text).peekable();
    let (_, first) = lines.next().ok_or_else(|| {
        ParseError::Invalid(
            "empty input: expected LightGBM text model starting with 'tree' header".into(),
        )
    })?;

    if first != "tree" {
        return Err(classify_foreign_or_bad_header(first, text));
    }

    let header = parse_header(&mut lines)?;
    let num_features = header.feature_names.len();
    let mut trees = Vec::new();
    let mut tree_offsets = Vec::new();
    let mut end_of_trees_offset = None;

    while let Some(&(offset, line)) = lines.peek() {
        if line.is_empty() {
            lines.next();
            continue;
        }
        if line == "end of trees" {
            lines.next();
            end_of_trees_offset = Some(offset);
            break;
        }
        let tree_idx = trees.len();
        tree_offsets.push(offset);
        let tree = parse_tree(&mut lines, tree_idx, num_features)?;
        trees.push(tree);
    }

    let Some(end_of_trees_offset) = end_of_trees_offset else {
        return Err(ParseError::Invalid(
            "missing 'end of trees' terminator".into(),
        ));
    };

    if let Some(sizes) = header.tree_sizes {
        validate_tree_sizes(&sizes, &tree_offsets, end_of_trees_offset)?;
    }

    Ok(Model {
        feature_names: header.feature_names,
        objective: header.objective,
        trees,
    })
}

fn classify_foreign_or_bad_header(first: &str, full_text: &str) -> ParseError {
    let trimmed = first.trim_start();
    if trimmed.starts_with('{') {
        if full_text.contains("\"learner\"") {
            return ParseError::Unsupported(
                "XGBoost JSON format is not supported; expected a LightGBM text model".into(),
            );
        }
        if full_text.contains("\"oblivious_trees\"") {
            return ParseError::Unsupported(
                "CatBoost JSON format is not supported; expected a LightGBM text model".into(),
            );
        }
        return ParseError::Unsupported(
            "JSON format is not supported; expected a LightGBM text model".into(),
        );
    }
    if trimmed.starts_with("CBM1") {
        return ParseError::Unsupported(
            "CatBoost binary format is not supported; expected a LightGBM text model".into(),
        );
    }
    ParseError::Invalid(format!(
        "unexpected LightGBM model header '{first}': expected first line 'tree'"
    ))
}

fn parse_header(lines: &mut Peekable<LineIter<'_>>) -> Result<Header, ParseError> {
    let mut version: Option<&str> = None;
    let mut num_class: Option<usize> = None;
    let mut num_tree_per_iteration: Option<usize> = None;
    let mut num_features: Option<usize> = None;
    let mut objective: Option<Objective> = None;
    let mut feature_names: Option<Vec<String>> = None;
    let mut tree_sizes: Option<Vec<usize>> = None;

    while let Some(&(_, line)) = lines.peek() {
        if line.is_empty() {
            lines.next();
            continue;
        }
        if line.starts_with("Tree=") || line == "end of trees" {
            break;
        }
        let (_, line) = lines.next().expect("peeked line must exist");

        if line == "average_output" {
            return Err(ParseError::Unsupported(
                "average_output (random forest / averaged output) is not supported".into(),
            ));
        }

        let (key, raw_value) = line
            .split_once('=')
            .ok_or_else(|| ParseError::Invalid(format!("malformed header line '{line}'")))?;
        let value = raw_value.trim();

        match key {
            "version" => {
                set_once(&mut version, value, "version", "header")?;
                if !matches!(value, "v3" | "v4") {
                    return Err(ParseError::Unsupported(format!(
                        "LightGBM model format version '{value}' is not supported"
                    )));
                }
            }
            "num_class" => {
                let parsed: usize = value.parse().map_err(|_| {
                    ParseError::Invalid(format!("invalid num_class '{value}' in header"))
                })?;
                if parsed == 0 {
                    return Err(ParseError::Invalid(
                        "invalid num_class=0 in header: must be 1".into(),
                    ));
                }
                if parsed != 1 {
                    return Err(ParseError::Unsupported(format!(
                        "num_class={parsed} (multiclass) is not supported"
                    )));
                }
                set_once(&mut num_class, parsed, "num_class", "header")?;
            }
            "num_tree_per_iteration" => {
                let parsed: usize = value.parse().map_err(|_| {
                    ParseError::Invalid(format!(
                        "invalid num_tree_per_iteration '{value}' in header"
                    ))
                })?;
                if parsed == 0 {
                    return Err(ParseError::Invalid(
                        "invalid num_tree_per_iteration=0 in header: must be 1".into(),
                    ));
                }
                if parsed != 1 {
                    return Err(ParseError::Unsupported(format!(
                        "num_tree_per_iteration={parsed} (multi-tree per iteration) is not supported"
                    )));
                }
                set_once(
                    &mut num_tree_per_iteration,
                    parsed,
                    "num_tree_per_iteration",
                    "header",
                )?;
            }
            "max_feature_idx" => {
                let max_idx: usize = value.parse().map_err(|_| {
                    ParseError::Invalid(format!("invalid max_feature_idx '{value}' in header"))
                })?;
                let count = max_idx.checked_add(1).ok_or_else(|| {
                    ParseError::Invalid(format!("max_feature_idx '{value}' overflows usize"))
                })?;
                set_once(&mut num_features, count, "max_feature_idx", "header")?;
            }
            "objective" => {
                let parsed = parse_objective(value)?;
                set_once(&mut objective, parsed, "objective", "header")?;
            }
            "average_output" => {
                return Err(ParseError::Unsupported(
                    "average_output (random forest / averaged output) is not supported".into(),
                ));
            }
            "feature_names" => {
                let names: Vec<String> = raw_value
                    .split(' ')
                    .filter(|name| !name.is_empty())
                    .map(str::to_owned)
                    .collect();
                set_once(&mut feature_names, names, "feature_names", "header")?;
            }
            "tree_sizes" => {
                let sizes = parse_usize_list(value, "tree_sizes", "header")?;
                set_once(&mut tree_sizes, sizes, "tree_sizes", "header")?;
            }
            _ => {}
        }
    }

    if num_class.is_none() {
        return Err(ParseError::Invalid("missing num_class in header".into()));
    }
    if num_tree_per_iteration.is_none() {
        return Err(ParseError::Invalid(
            "missing num_tree_per_iteration in header".into(),
        ));
    }
    let num_features = num_features
        .ok_or_else(|| ParseError::Invalid("missing max_feature_idx in header".into()))?;
    let feature_names = feature_names
        .ok_or_else(|| ParseError::Invalid("missing feature_names in header".into()))?;
    if feature_names.len() != num_features {
        return Err(ParseError::Invalid(format!(
            "feature_names count ({}) does not match max_feature_idx + 1 ({num_features})",
            feature_names.len()
        )));
    }
    let objective = objective.ok_or_else(|| {
        ParseError::Unsupported(
            "missing objective in header (custom or unspecified objective is not supported)".into(),
        )
    })?;

    Ok(Header {
        feature_names,
        objective,
        tree_sizes,
    })
}

fn parse_objective(raw: &str) -> Result<Objective, ParseError> {
    let mut tokens = raw.split_whitespace();
    let Some(name) = tokens.next() else {
        return Err(ParseError::Unsupported(
            "empty or custom objective is not supported".into(),
        ));
    };

    match name {
        "regression" => {
            if let Some(extra) = tokens.next() {
                return Err(ParseError::Unsupported(format!(
                    "regression objective transform '{extra}' in '{raw}' is not supported"
                )));
            }
            Ok(Objective::Regression)
        }
        "binary" => {
            let param = tokens.next().ok_or_else(|| {
                ParseError::Invalid(
                    "binary objective is missing sigmoid parameter (expected 'binary sigmoid:<scale>')"
                        .into(),
                )
            })?;
            if let Some(extra) = tokens.next() {
                return Err(ParseError::Unsupported(format!(
                    "extra parameter '{extra}' in binary objective '{raw}' is not supported"
                )));
            }
            let scale_str = param.strip_prefix("sigmoid:").ok_or_else(|| {
                ParseError::Invalid(format!(
                    "invalid binary objective parameter '{param}': expected 'sigmoid:<scale>'"
                ))
            })?;
            let sigmoid: f64 = scale_str.parse().map_err(|_| {
                ParseError::Invalid(format!(
                    "invalid binary objective sigmoid scale '{scale_str}'"
                ))
            })?;
            if !sigmoid.is_finite() || sigmoid <= 0.0 {
                return Err(ParseError::Invalid(format!(
                    "invalid binary objective sigmoid scale '{scale_str}': must be finite and positive"
                )));
            }
            Ok(Objective::Binary { sigmoid })
        }
        "none" | "custom" => Err(ParseError::Unsupported(format!(
            "custom objective '{raw}' is not supported"
        ))),
        _ => Err(ParseError::Unsupported(format!(
            "objective '{raw}' is not supported"
        ))),
    }
}

fn parse_tree(
    lines: &mut Peekable<LineIter<'_>>,
    expected_idx: usize,
    num_features: usize,
) -> Result<Tree, ParseError> {
    let (_, header_line) = lines.next().ok_or_else(|| {
        ParseError::Invalid(format!(
            "unexpected end of input before Tree={expected_idx}"
        ))
    })?;
    let idx_str = header_line.strip_prefix("Tree=").ok_or_else(|| {
        ParseError::Invalid(format!(
            "expected 'Tree={expected_idx}', got '{header_line}'"
        ))
    })?;
    let actual_idx: usize = idx_str
        .parse()
        .map_err(|_| ParseError::Invalid(format!("invalid tree index in '{header_line}'")))?;
    if actual_idx != expected_idx {
        return Err(ParseError::Invalid(format!(
            "expected Tree={expected_idx}, got Tree={actual_idx}"
        )));
    }

    let context = format!("tree {expected_idx}");
    let mut raw = RawTree::default();

    while let Some(&(_, line)) = lines.peek() {
        if line.is_empty() {
            lines.next();
            continue;
        }
        if line.starts_with("Tree=") || line == "end of trees" {
            break;
        }
        let (_, line) = lines.next().expect("peeked line must exist");
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| ParseError::Invalid(format!("malformed line '{line}' in {context}")))?;
        let value = value.trim();

        match key {
            "num_leaves" => set_once(&mut raw.num_leaves, value, "num_leaves", &context)?,
            "num_cat" => set_once(&mut raw.num_cat, value, "num_cat", &context)?,
            "is_linear" => set_once(&mut raw.is_linear, value, "is_linear", &context)?,
            "split_feature" => {
                set_once(&mut raw.split_feature, value, "split_feature", &context)?;
            }
            "threshold" => set_once(&mut raw.threshold, value, "threshold", &context)?,
            "decision_type" => {
                set_once(&mut raw.decision_type, value, "decision_type", &context)?;
            }
            "left_child" => set_once(&mut raw.left_child, value, "left_child", &context)?,
            "right_child" => set_once(&mut raw.right_child, value, "right_child", &context)?,
            "leaf_value" => set_once(&mut raw.leaf_value, value, "leaf_value", &context)?,
            "shrinkage" => set_once(&mut raw.shrinkage, value, "shrinkage", &context)?,
            "cat_boundaries" | "cat_threshold" if !value.is_empty() => {
                return Err(ParseError::Unsupported(format!(
                    "{context} contains {key}: categorical splits are not supported"
                )));
            }
            "leaf_const" | "leaf_features" | "leaf_coeff" if !value.is_empty() => {
                return Err(ParseError::Unsupported(format!(
                    "{context} contains {key}: linear trees are not supported"
                )));
            }
            _ => {}
        }
    }

    if let Some(linear_str) = raw.is_linear {
        match linear_str {
            "0" | "false" => {}
            "1" | "true" => {
                return Err(ParseError::Unsupported(format!(
                    "{context} has is_linear={linear_str}: linear trees are not supported"
                )));
            }
            _ => {
                return Err(ParseError::Invalid(format!(
                    "invalid is_linear value '{linear_str}' in {context}"
                )));
            }
        }
    }

    if let Some(cat_str) = raw.num_cat {
        let num_cat: usize = cat_str.parse().map_err(|_| {
            ParseError::Invalid(format!("invalid num_cat value '{cat_str}' in {context}"))
        })?;
        if num_cat > 0 {
            return Err(ParseError::Unsupported(format!(
                "{context} has num_cat={num_cat}: categorical splits are not supported"
            )));
        }
    }

    let num_leaves_str = raw
        .num_leaves
        .ok_or_else(|| ParseError::Invalid(format!("missing num_leaves in {context}")))?;
    let num_leaves: usize = num_leaves_str.parse().map_err(|_| {
        ParseError::Invalid(format!(
            "invalid num_leaves '{num_leaves_str}' in {context}"
        ))
    })?;
    if num_leaves == 0 {
        return Err(ParseError::Invalid(format!(
            "invalid num_leaves=0 in {context}: tree must have at least one leaf"
        )));
    }
    let num_splits = num_leaves - 1;

    let leaf_value_str = raw
        .leaf_value
        .ok_or_else(|| ParseError::Invalid(format!("missing leaf_value in {context}")))?;
    let leaf_values = parse_f64_list(leaf_value_str, "leaf_value", &context, true)?;
    if leaf_values.len() != num_leaves {
        return Err(ParseError::Invalid(format!(
            "{context} leaf_value length ({}) does not match num_leaves ({num_leaves})",
            leaf_values.len()
        )));
    }

    let shrinkage = match raw.shrinkage {
        Some(s) => {
            let value: f64 = s.parse().map_err(|_| {
                ParseError::Invalid(format!("invalid shrinkage '{s}' in {context}"))
            })?;
            if !value.is_finite() {
                return Err(ParseError::Invalid(format!(
                    "non-finite shrinkage '{s}' in {context}"
                )));
            }
            value
        }
        None => 1.0,
    };

    let split_features = parse_split_array(
        raw.split_feature,
        num_splits,
        "split_feature",
        &context,
        |s| parse_usize_list(s, "split_feature", &context),
    )?;
    let thresholds = parse_split_array(raw.threshold, num_splits, "threshold", &context, |s| {
        parse_f64_list(s, "threshold", &context, false)
    })?;
    let decision_types = parse_split_array(
        raw.decision_type,
        num_splits,
        "decision_type",
        &context,
        |s| parse_decision_types(s, &context),
    )?;
    let left_children =
        parse_split_array(raw.left_child, num_splits, "left_child", &context, |s| {
            parse_i64_list(s, "left_child", &context)
        })?;
    let right_children =
        parse_split_array(raw.right_child, num_splits, "right_child", &context, |s| {
            parse_i64_list(s, "right_child", &context)
        })?;

    let mut splits = Vec::with_capacity(num_splits);
    for (split_idx, (missing, default_left)) in decision_types.into_iter().enumerate() {
        let feature = split_features[split_idx];
        if feature >= num_features {
            return Err(ParseError::Invalid(format!(
                "{context} split {split_idx} feature index {feature} exceeds max_feature_idx {}",
                num_features - 1
            )));
        }
        let left = decode_child(
            left_children[split_idx],
            num_splits,
            num_leaves,
            expected_idx,
            split_idx,
            "left",
        )?;
        let right = decode_child(
            right_children[split_idx],
            num_splits,
            num_leaves,
            expected_idx,
            split_idx,
            "right",
        )?;
        splits.push(Split {
            feature,
            threshold: thresholds[split_idx],
            missing,
            default_left,
            left,
            right,
        });
    }

    validate_topology(&splits, num_leaves, expected_idx)?;

    Ok(Tree {
        splits,
        leaf_values,
        shrinkage,
    })
}

fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    field: &str,
    context: &str,
) -> Result<(), ParseError> {
    if slot.is_some() {
        return Err(ParseError::Invalid(format!(
            "duplicate {field} in {context}"
        )));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_split_array<T, F>(
    raw: Option<&str>,
    expected_len: usize,
    field: &str,
    context: &str,
    parser: F,
) -> Result<Vec<T>, ParseError>
where
    F: FnOnce(&str) -> Result<Vec<T>, ParseError>,
{
    let values = match raw {
        Some(s) => parser(s)?,
        None if expected_len == 0 => Vec::new(),
        None => {
            return Err(ParseError::Invalid(format!("missing {field} in {context}")));
        }
    };
    if values.len() != expected_len {
        return Err(ParseError::Invalid(format!(
            "{context} {field} length ({}) does not match expected split count ({expected_len})",
            values.len()
        )));
    }
    Ok(values)
}

fn parse_usize_list(raw: &str, field: &str, context: &str) -> Result<Vec<usize>, ParseError> {
    raw.split_whitespace()
        .map(|token| {
            token.parse::<usize>().map_err(|_| {
                ParseError::Invalid(format!("invalid {field} entry '{token}' in {context}"))
            })
        })
        .collect()
}

fn parse_i64_list(raw: &str, field: &str, context: &str) -> Result<Vec<i64>, ParseError> {
    raw.split_whitespace()
        .map(|token| {
            token.parse::<i64>().map_err(|_| {
                ParseError::Invalid(format!("invalid {field} entry '{token}' in {context}"))
            })
        })
        .collect()
}

fn parse_f64_list(
    raw: &str,
    field: &str,
    context: &str,
    require_finite: bool,
) -> Result<Vec<f64>, ParseError> {
    raw.split_whitespace()
        .map(|token| {
            let value: f64 = token.parse().map_err(|_| {
                ParseError::Invalid(format!("invalid {field} entry '{token}' in {context}"))
            })?;
            // A finite decimal such as 1e999 can round to infinity during parsing.
            // Only explicit infinity literals are valid non-finite thresholds.
            if !value.is_finite() {
                let literal = token.trim_start_matches(['+', '-']);
                if !require_finite
                    && (literal.eq_ignore_ascii_case("inf")
                        || literal.eq_ignore_ascii_case("infinity"))
                {
                    return Ok(value);
                }
                return Err(ParseError::Invalid(format!(
                    "invalid non-finite {field} entry '{token}' in {context}"
                )));
            }
            Ok(value)
        })
        .collect()
}

fn parse_decision_types(raw: &str, context: &str) -> Result<Vec<(MissingType, bool)>, ParseError> {
    raw.split_whitespace()
        .enumerate()
        .map(|(split_idx, token)| {
            let code: u8 = token.parse().map_err(|_| {
                ParseError::Invalid(format!(
                    "invalid decision_type entry '{token}' at split {split_idx} in {context}"
                ))
            })?;
            if (code & !DEFINED_DECISION_BITS) != 0 {
                return Err(ParseError::Invalid(format!(
                    "invalid decision_type code {code} at split {split_idx} in {context}"
                )));
            }
            if (code & CATEGORICAL_MASK) != 0 {
                return Err(ParseError::Unsupported(format!(
                    "categorical split in decision_type {code} at split {split_idx} in {context} is not supported"
                )));
            }
            let default_left = (code & DEFAULT_LEFT_MASK) != 0;
            let missing = match (code >> MISSING_TYPE_SHIFT) & MISSING_TYPE_MASK {
                0 => MissingType::None,
                1 => MissingType::Zero,
                2 => MissingType::NaN,
                _ => {
                    return Err(ParseError::Invalid(format!(
                        "invalid missing-value mode in decision_type {code} at split {split_idx} in {context}"
                    )));
                }
            };
            Ok((missing, default_left))
        })
        .collect()
}

fn decode_child(
    raw: i64,
    num_splits: usize,
    num_leaves: usize,
    tree_idx: usize,
    split_idx: usize,
    side: &str,
) -> Result<Child, ParseError> {
    if raw >= 0 {
        let index = usize::try_from(raw).map_err(|_| {
            ParseError::Invalid(format!(
                "tree {tree_idx} split {split_idx} {side}_child split index {raw} out of range"
            ))
        })?;
        if index >= num_splits {
            return Err(ParseError::Invalid(format!(
                "tree {tree_idx} split {split_idx} {side}_child split index {index} out of range (num_splits={num_splits})"
            )));
        }
        Ok(Child::Split(index))
    } else {
        let leaf_raw = !raw;
        let index = usize::try_from(leaf_raw).map_err(|_| {
            ParseError::Invalid(format!(
                "tree {tree_idx} split {split_idx} {side}_child leaf index {raw} out of range"
            ))
        })?;
        if index >= num_leaves {
            return Err(ParseError::Invalid(format!(
                "tree {tree_idx} split {split_idx} {side}_child leaf index {index} out of range (num_leaves={num_leaves})"
            )));
        }
        Ok(Child::Leaf(index))
    }
}

fn validate_topology(
    splits: &[Split],
    num_leaves: usize,
    tree_idx: usize,
) -> Result<(), ParseError> {
    if splits.is_empty() {
        return Ok(());
    }

    let mut visited_splits = vec![false; splits.len()];
    let mut visited_leaves = vec![false; num_leaves];
    let mut stack = Vec::with_capacity(splits.len());

    visited_splits[0] = true;
    stack.push(0);

    while let Some(split_idx) = stack.pop() {
        let split = &splits[split_idx];
        for child in [&split.left, &split.right] {
            match *child {
                Child::Split(next) => {
                    if next == 0 {
                        return Err(ParseError::Invalid(format!(
                            "tree {tree_idx} split {split_idx} creates a cycle back to root node 0"
                        )));
                    }
                    if visited_splits[next] {
                        return Err(ParseError::Invalid(format!(
                            "tree {tree_idx} split node {next} has multiple parents or lies on a cycle"
                        )));
                    }
                    visited_splits[next] = true;
                    stack.push(next);
                }
                Child::Leaf(leaf) => {
                    if visited_leaves[leaf] {
                        return Err(ParseError::Invalid(format!(
                            "tree {tree_idx} leaf node {leaf} is referenced by multiple parents"
                        )));
                    }
                    visited_leaves[leaf] = true;
                }
            }
        }
    }

    if let Some(unreachable_split) = visited_splits.iter().position(|&v| !v) {
        return Err(ParseError::Invalid(format!(
            "tree {tree_idx} split node {unreachable_split} is unreachable from root"
        )));
    }
    if let Some(unreachable_leaf) = visited_leaves.iter().position(|&v| !v) {
        return Err(ParseError::Invalid(format!(
            "tree {tree_idx} leaf node {unreachable_leaf} is unreachable from root"
        )));
    }

    Ok(())
}

fn validate_tree_sizes(
    sizes: &[usize],
    tree_offsets: &[usize],
    end_of_trees_offset: usize,
) -> Result<(), ParseError> {
    if sizes.len() != tree_offsets.len() {
        return Err(ParseError::Invalid(format!(
            "tree_sizes count ({}) does not match parsed tree count ({})",
            sizes.len(),
            tree_offsets.len()
        )));
    }

    for (idx, &declared_size) in sizes.iter().enumerate() {
        let start = tree_offsets[idx];
        let next_start = tree_offsets
            .get(idx + 1)
            .copied()
            .unwrap_or(end_of_trees_offset);
        let actual_size = next_start - start;
        if declared_size != actual_size {
            return Err(ParseError::Invalid(format!(
                "tree_sizes entry {idx} ({declared_size}) does not match serialized tree {idx} byte length ({actual_size})"
            )));
        }
    }

    Ok(())
}
