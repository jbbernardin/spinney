//! Compare all interleaved row lookup paths with the direct tree walk.
mod common;

use spinney::{Flat, Naive, Predictor};

#[test]
fn last_feature_at_buffer_and_scan_boundaries() {
    for width in [32, 33, 256, 257, 1024, 1025] {
        let features = (0..width).map(|i| format!("f{i}")).collect::<Vec<_>>();
        let last = (width - 1).to_string();
        for count in [8, 16, 31, 32, 47] {
            let trees = (0..count)
                .map(|i| {
                    let mode = ["2", "6", "8", "10"][i % 4];
                    common::tree(&last, "0", mode, "-1", "-2", "1 2")
                })
                .collect::<Vec<_>>();
            let text = common::model("regression", &trees)
                .replace("max_feature_idx=1", &format!("max_feature_idx={last}"))
                .replace(
                    "feature_names=x y",
                    &format!("feature_names={}", features.join(" ")),
                )
                .replace("feature_infos=[-10:10] [-10:10]\n", "");
            let flat = text.parse::<Flat>().unwrap();
            let naive = text.parse::<Naive>().unwrap();
            for x in [1., -1., 1e-40, 0., f64::NAN, f64::INFINITY] {
                let mut row = vec![1.; width];
                row[width - 1] = x;
                assert_eq!(
                    flat.predict_raw(&row).unwrap().to_bits(),
                    naive.predict_raw(&row).unwrap().to_bits(),
                    "{width} {count} {x}"
                );
            }
        }
    }
}

#[test]
fn wide_fixture_trees_share_the_frontier_and_finish_in_tree_order() {
    let source = include_str!("fixtures/leaves_255/model.txt");
    let (header, body) = source.split_once("Tree=0\n").unwrap();
    let trees = body
        .split_once("end of trees")
        .unwrap()
        .0
        .split_once("Tree=1\n")
        .unwrap();
    let rows = include_str!("fixtures/leaves_255/inputs.csv");
    for count in [8, 16, 17, 47] {
        let mut text = header.split_once("tree_sizes=").unwrap().0.to_owned();
        for i in 0..count {
            let tree = if i % 2 == 0 { trees.0 } else { trees.1 };
            text.push_str(&format!("Tree={i}\n{tree}"));
        }
        text.push_str("end of trees\n");
        let flat = text.parse::<Flat>().unwrap();
        let naive = text.parse::<Naive>().unwrap();
        for line in rows.lines() {
            let mut row: Vec<f64> = line.split(',').map(|v| v.parse().unwrap()).collect();
            for k in 0..=row.len() {
                if k > 0 {
                    row[k - 1] = if k % 2 == 0 { f64::NAN } else { 1e-40 };
                }
                assert_eq!(
                    flat.predict_raw(&row).unwrap().to_bits(),
                    naive.predict_raw(&row).unwrap().to_bits()
                );
            }
        }
    }
}
