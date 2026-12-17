use std::str::FromStr;

use spinney::{Model, ParseError};

const BASE_HEADER: &str = "tree\n\
version=v4\n\
num_class=1\n\
num_tree_per_iteration=1\n\
max_feature_idx=1\n\
objective=regression\n\
feature_names=a b\n";

#[test]
fn handles_crlf_and_omitted_constant_tree_arrays() {
    let tree_block = "Tree=0\nnum_leaves=1\nleaf_value=2.5\n\n".replace('\n', "\r\n");
    let header = format!("{BASE_HEADER}tree_sizes={}\n\n", tree_block.len()).replace('\n', "\r\n");
    let model_text = format!("{header}{tree_block}end of trees\r\n");

    let model = Model::from_str(&model_text).unwrap();
    assert_eq!(model.trees.len(), 1);
    assert!(model.trees[0].splits.is_empty());
    assert_eq!(model.trees[0].leaf_values, [2.5]);
    assert_eq!(model.trees[0].shrinkage, 1.0);
}

#[test]
fn allows_zero_trees_with_empty_tree_sizes() {
    let text = format!("{BASE_HEADER}tree_sizes=\n\nend of trees\n");
    let model = Model::from_str(&text).unwrap();
    assert!(model.trees.is_empty());
}

#[test]
fn rejects_truncation_sequence_and_size_mismatch() {
    let truncated = format!("{BASE_HEADER}\nTree=0\nnum_leaves=1\nleaf_value=1\n");
    assert!(matches!(
        Model::from_str(&truncated),
        Err(ParseError::Invalid(_))
    ));

    let wrong_index = format!("{BASE_HEADER}\nTree=1\nnum_leaves=1\nleaf_value=1\nend of trees\n");
    assert!(matches!(
        Model::from_str(&wrong_index),
        Err(ParseError::Invalid(_))
    ));

    let wrong_sizes = format!(
        "{BASE_HEADER}tree_sizes=10 20\n\nTree=0\nnum_leaves=1\nleaf_value=1\nend of trees\n"
    );
    assert!(matches!(
        Model::from_str(&wrong_sizes),
        Err(ParseError::Invalid(_))
    ));
}

#[test]
fn rejects_disconnected_cycle_and_high_decision_bits() {
    let disconnected_cycle = format!(
        "{BASE_HEADER}\n\
Tree=0\n\
num_leaves=4\n\
split_feature=0 0 0\n\
threshold=1 2 3\n\
decision_type=0 0 0\n\
left_child=-1 2 1\n\
right_child=-2 -3 -4\n\
leaf_value=1 2 3 4\n\
end of trees\n"
    );
    assert!(matches!(
        Model::from_str(&disconnected_cycle),
        Err(ParseError::Invalid(_))
    ));

    let high_bits = format!(
        "{BASE_HEADER}\n\
Tree=0\n\
num_leaves=2\n\
split_feature=0\n\
threshold=1\n\
decision_type=16\n\
left_child=-1\n\
right_child=-2\n\
leaf_value=1 2\n\
end of trees\n"
    );
    assert!(matches!(
        Model::from_str(&high_bits),
        Err(ParseError::Invalid(_))
    ));
}

#[test]
fn rejects_unsupported_version_and_malformed_binary_objective() {
    let old_version = BASE_HEADER.replace("version=v4", "version=v2") + "end of trees\n";
    assert!(matches!(
        Model::from_str(&old_version),
        Err(ParseError::Unsupported(_))
    ));

    let missing_sigmoid =
        BASE_HEADER.replace("objective=regression", "objective=binary") + "end of trees\n";
    assert!(matches!(
        Model::from_str(&missing_sigmoid),
        Err(ParseError::Invalid(_))
    ));
}

#[test]
fn rejects_non_finite_leaves_nan_threshold_and_duplicates() {
    let nan_leaf = format!("{BASE_HEADER}\nTree=0\nnum_leaves=1\nleaf_value=NaN\nend of trees\n");
    assert!(matches!(
        Model::from_str(&nan_leaf),
        Err(ParseError::Invalid(_))
    ));

    let nan_threshold = format!(
        "{BASE_HEADER}\n\
Tree=0\n\
num_leaves=2\n\
split_feature=0\n\
threshold=NaN\n\
decision_type=0\n\
left_child=-1\n\
right_child=-2\n\
leaf_value=1 2\n\
end of trees\n"
    );
    assert!(matches!(
        Model::from_str(&nan_threshold),
        Err(ParseError::Invalid(_))
    ));

    let dup_key =
        format!("{BASE_HEADER}\nTree=0\nnum_leaves=1\nnum_leaves=1\nleaf_value=1\nend of trees\n");
    assert!(matches!(
        Model::from_str(&dup_key),
        Err(ParseError::Invalid(_))
    ));
}

#[test]
fn rejects_all_average_output_spellings() {
    for line in [
        "average_output",
        "average_output=",
        "average_output=0",
        "average_output=false",
        "average_output=1",
        "average_output=true",
    ] {
        let text = format!("{BASE_HEADER}{line}\n\nend of trees\n");
        assert!(
            matches!(Model::from_str(&text), Err(ParseError::Unsupported(_))),
            "expected Unsupported for header line '{line}'"
        );
    }
}

#[test]
fn preserves_unicode_whitespace_in_feature_names() {
    let nbsp_internal = BASE_HEADER.replace(
        "feature_names=a b",
        "feature_names=price\u{00A0}usd count\t1",
    ) + "end of trees\n";
    let model = Model::from_str(&nbsp_internal).unwrap();
    assert_eq!(model.feature_names, ["price\u{00A0}usd", "count\t1"]);

    let nbsp_edges = BASE_HEADER.replace("feature_names=a b", "feature_names=\u{00A0}a b\u{00A0}")
        + "end of trees\n";
    let model = Model::from_str(&nbsp_edges).unwrap();
    assert_eq!(model.feature_names, ["\u{00A0}a", "b\u{00A0}"]);

    let extra_ascii_spaces =
        BASE_HEADER.replace("feature_names=a b", "feature_names= a  b ") + "end of trees\n";
    let model = Model::from_str(&extra_ascii_spaces).unwrap();
    assert_eq!(model.feature_names, ["a", "b"]);
}

#[test]
fn rejects_mismatched_tree_sizes_with_matching_entry_count() {
    let tree0 = "Tree=0\nnum_leaves=1\nleaf_value=1.5\n\n";
    let tree1 = "Tree=1\nnum_leaves=2\nsplit_feature=0\nthreshold=0.5\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=1 2\n\n";
    let valid = format!(
        "{BASE_HEADER}tree_sizes={} {}\n\n{tree0}{tree1}end of trees\n",
        tree0.len(),
        tree1.len()
    );
    assert_eq!(Model::from_str(&valid).unwrap().trees.len(), 2);

    for bad_sizes in [
        format!("0 {}", tree1.len()),
        "0 100".to_string(),
        format!("{} {}", tree1.len(), tree0.len()),
        format!("{} {}", tree0.len() + 1, tree1.len() - 1),
        format!("{} 0", tree0.len()),
        format!("{} {}", tree0.len(), tree1.len() + 1),
    ] {
        let bad = format!("{BASE_HEADER}tree_sizes={bad_sizes}\n\n{tree0}{tree1}end of trees\n");
        let err = Model::from_str(&bad).unwrap_err();
        assert!(
            matches!(err, ParseError::Invalid(_)),
            "expected Invalid for tree_sizes='{bad_sizes}', got {err:?}"
        );
        assert!(
            err.to_string().contains("tree_sizes"),
            "expected diagnostic mentioning tree_sizes, got '{err}'"
        );
    }

    let bad_single = format!("{BASE_HEADER}tree_sizes=0\n\n{tree0}end of trees\n");
    assert!(matches!(
        Model::from_str(&bad_single),
        Err(ParseError::Invalid(_))
    ));
}

#[test]
fn rejects_decimal_overflow_but_accepts_explicit_infinite_thresholds() {
    let parse = |threshold: &str| {
        format!("{BASE_HEADER}\nTree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nthreshold={threshold}\ndecision_type=0\nleft_child=-1\nright_child=-2\nleaf_value=1 2\nend of trees\n").parse::<Model>()
    };
    for token in ["1e999", "-1e999", "1.8e308"] {
        assert!(
            matches!(parse(token), Err(ParseError::Invalid(message)) if message.contains("threshold")),
            "{token}"
        );
    }
    for (token, expected) in [
        ("inf", f64::INFINITY),
        ("-inf", f64::NEG_INFINITY),
        ("+Infinity", f64::INFINITY),
        ("1e308", 1e308),
    ] {
        assert_eq!(parse(token).unwrap().trees[0].splits[0].threshold, expected);
    }
}

#[test]
fn loads_every_reference_model() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for case in [
        "binary_basic",
        "leaves_255",
        "missing_nan",
        "missing_zero",
        "regression_basic",
        "single_leaf",
    ] {
        let text = std::fs::read_to_string(root.join(case).join("model.txt")).unwrap();
        let model = text
            .parse::<Model>()
            .unwrap_or_else(|e| panic!("{case}: {e}"));
        assert!(!model.trees.is_empty(), "{case}");
        assert_eq!(
            model.trees.len(),
            text.lines()
                .filter(|line| line.starts_with("Tree="))
                .count()
        );
    }
}
