//! Small numerical models assembled in memory for standalone contract tests.

pub fn model(objective: &str, trees: &[String]) -> String {
    let mut sizes = Vec::new();
    let mut body = String::new();
    for (index, tree) in trees.iter().enumerate() {
        let section = format!("Tree={index}\n{tree}\n\n\n");
        sizes.push(section.len().to_string());
        body.push_str(&section);
    }
    format!(
        "tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective={objective}
feature_names=x y
feature_infos=[-10:10] [-10:10]
tree_sizes={}

{body}end of trees\n",
        sizes.join(" ")
    )
}

pub fn tree(
    features: &str,
    thresholds: &str,
    decisions: &str,
    left: &str,
    right: &str,
    leaves: &str,
) -> String {
    let count = leaves.split_whitespace().count();
    format!(
        "num_leaves={count}
num_cat=0
split_feature={features}
threshold={thresholds}
decision_type={decisions}
left_child={left}
right_child={right}
leaf_value={leaves}
is_linear=0
shrinkage=0.25"
    )
}
