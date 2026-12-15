use spinney::{Naive, Predictor};
use std::str::FromStr;

#[test]
fn empty_tree_list_and_extreme_binary_scores() {
    let empty = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nfeature_names=x\nobjective=binary sigmoid:1\nend of trees\n";
    let model = Naive::from_str(empty).expect("valid empty binary model");
    assert_eq!(
        model.predict_raw(&[1.0]).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(model.predict(&[1.0]).unwrap(), 0.5);

    let high = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nfeature_names=x\nobjective=binary sigmoid:1\n\
                    Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value=1000\nend of trees\n";
    let high_model = Naive::from_str(high).unwrap();
    assert_eq!(high_model.predict(&[0.0]).unwrap(), 1.0);

    let low = "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nmax_feature_idx=0\nfeature_names=x\nobjective=binary sigmoid:1\n\
                   Tree=0\nnum_leaves=1\nnum_cat=0\nleaf_value=-1000\nend of trees\n";
    let low_model = Naive::from_str(low).unwrap();
    assert_eq!(low_model.predict(&[0.0]).unwrap(), 0.0);

    let err = low_model.predict_raw(&[]).unwrap_err();
    assert!(err.to_string().contains("expected row of width 1, got 0"));
}
