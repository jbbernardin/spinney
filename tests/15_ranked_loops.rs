#[path = "support/allocations.rs"]
mod allocations;
mod common;
#[path = "support/reference.rs"]
mod reference;

use common::{model, tree};
use spinney::{Error, Naive, Predictor, Ranked};

#[test]
fn matches_official_lightgbm_fixtures() {
    reference::check_fixtures::<Ranked>();
}

// Include the first prediction in allocation checks, before any warmup.
fn check(text: &str, rows: impl IntoIterator<Item = impl AsRef<[f64]>>) {
    let naive = text.parse::<Naive>().unwrap();
    let ranked = text.parse::<Ranked>().unwrap();
    for input in rows {
        let row = input.as_ref();
        let expected = naive.predict_raw(row).unwrap();
        let transformed = naive.predict(row).unwrap();
        let before = allocations::count();
        let raw = ranked.predict_raw(row).unwrap();
        let output = ranked.predict(row).unwrap();
        assert_eq!(allocations::count(), before);
        assert_eq!(raw.to_bits(), expected.to_bits(), "row {row:?}");
        assert!(
            (output - transformed).abs() <= 1e-12 * transformed.abs(),
            "row {row:?}"
        );
    }
}

fn constant(value: &str) -> String {
    format!("num_leaves=1\nnum_cat=0\nleaf_value={value}")
}

fn stump(column: usize, cut: f64, mode: &str) -> String {
    tree(
        &column.to_string(),
        &cut.to_string(),
        mode,
        "-1",
        "-2",
        "0 1",
    )
}

// Repeated thresholds isolate node offset limits from cutpoint limits.
fn chain(depth: i32) -> String {
    chain_at(depth, 0)
}

fn chain_at(depth: i32, cut: i32) -> String {
    let list = |values: Vec<i32>| {
        values
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    };
    let zeros = list(vec![0; depth as usize]);
    tree(
        &zeros,
        &list(vec![cut; depth as usize]),
        &zeros,
        &list((0..depth).map(|i| !i).collect()),
        &list((1..depth).chain([!depth]).collect()),
        &list((0..=depth).collect()),
    )
}

#[test]
fn mixed_depths_and_constant_roots_in_every_lane_and_tail() {
    let mut group = [
        constant("0.125"),
        chain(13),
        stump(1, -0.5, "2"),
        chain(2),
        tree("1 0 1", "2 -1 0", "0 2 0", "2 -4 -2", "1 -1 -3", "9 8 7 6"),
        constant("-0.25"),
        chain(7),
        stump(0, 1.5, "0"),
    ];
    for tail in 0..8 {
        let trees = group
            .iter()
            .cycle()
            .take(16 + tail)
            .cloned()
            .collect::<Vec<_>>();
        check(
            &model("regression", &trees),
            [
                [1., -1.],
                [-2., 4.],
                [2., 3.],
                [0., 2.],
                [0., 4.],
                [f64::NAN, -0.5],
                [1., -1.],
            ],
        );
        group.rotate_left(1);
    }
    check(
        &model("regression", &vec![constant("1.25"); 17]),
        [[0., 1.]],
    );
}

#[test]
fn preserves_rounding_across_groups_and_applies_binary_sigmoid_once() {
    let mut trees = vec![constant("0"); 6];
    trees.extend([
        constant("1e20"),
        stump(0, 0., "0"),
        constant("-1e20"),
        stump(1, 0., "2"),
        constant("-0.375"),
    ]);
    check(
        &model("binary sigmoid:2.75", &trees),
        [[1., 1.], [1., -1.], [0., 0.]],
    );
}

#[test]
fn distinct_adjacent_f64_cuts_at_and_beyond_rank_capacity() {
    let base = 1.0_f64.to_bits();
    for count in [
        1, 2, 3, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 254, 255, 256,
    ] {
        let mut trees = (0..count)
            .rev()
            .map(|i| stump(0, f64::from_bits(base + i), "0"))
            .collect::<Vec<_>>();
        // At 255 cuts the duplicate completes a group and the chain starts the tail.
        trees.extend([stump(0, 1., "2"), chain_at(9, 1), constant("0.5")]);
        check(
            &model("regression", &trees),
            (base - 1..=base + count).map(|bits| [f64::from_bits(bits), 0.]),
        );
    }
}

#[test]
fn maximum_ordinal_with_a_deep_lane_in_a_full_group() {
    let mut trees = (1..=255)
        .map(|cut| stump(0, f64::from(cut), "0"))
        .collect::<Vec<_>>();
    // The last seven stumps finish while lane eight still traverses the chain.
    // Above 255, the feature ordinal equals the rank reserved for leaves.
    trees.push(chain_at(9, 255));
    check(
        &model("regression", &trees),
        [254., 255., 256., f64::INFINITY, f64::NAN].map(|x| [x, 0.]),
    );
}

#[test]
fn dense_zero_boundary_and_missing_directions() {
    let z = 1e-35_f32 as f64;
    let inside = f64::from_bits(z.to_bits() - 1);
    let outside = f64::from_bits(z.to_bits() + 1);
    let probes = [
        f64::NEG_INFINITY,
        -outside,
        -z,
        -inside,
        -0.,
        0.,
        inside,
        z,
        outside,
        f64::INFINITY,
        f64::NAN,
    ];
    for mode in ["0", "2", "4", "6", "8", "10"] {
        let mut trees = [-0., 0., -z / 2., z / 2., -1., 1., -z, z]
            .map(|cut| stump(0, cut, "0"))
            .to_vec();
        trees.push(stump(1, -0.5, mode));
        trees.push(tree("1", "0.5", mode, "-1", "-2", "-4 4"));
        check(&model("regression", &trees), probes.map(|x| [x, x]));
    }
    check(
        &model(
            "regression",
            &[
                stump(0, f64::NEG_INFINITY, "0"),
                stump(1, f64::INFINITY, "2"),
            ],
        ),
        probes.map(|x| [x, x]),
    );
}

#[test]
fn sparse_columns_and_active_feature_capacity() {
    let names = (0..513)
        .map(|i| format!("x{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    for used in [1, 256, 257] {
        let trees = (0..used)
            .map(|i| stump(512 - 2 * i, i as f64, "0"))
            .collect::<Vec<_>>();
        let text = model("regression", &trees)
            .replace("max_feature_idx=1", "max_feature_idx=512")
            .replace("feature_names=x y", &format!("feature_names={names}"))
            .replace("feature_infos=[-10:10] [-10:10]\n", "");
        check(
            &text,
            (0..used).map(|i| {
                let mut row = vec![-1.; 513];
                row[512 - 2 * i] = i as f64 + 0.5;
                row
            }),
        );
    }
}

#[test]
fn tree_local_offsets_and_oversized_tree_fallback() {
    // The combined node array exceeds u16 even when each tree fits.
    check(
        &model("regression", &vec![chain(128); 257]),
        [[1., 0.], [0., 0.]],
    );
    for depth in [32767, 32768, 65536] {
        let mut trees = vec![constant("0.25"); 8];
        trees[1] = chain(depth);
        trees[6] = chain(3);
        trees.push(chain(5));
        check(
            &model("regression", &trees),
            [[1., 0.], [-1., 0.], [1., 0.]],
        );
    }
}

#[test]
fn checks_full_width_including_unused_columns() {
    for mode in ["0", "4", "8"] {
        let ranked = model("binary sigmoid:2", &[stump(0, 1., mode)])
            .parse::<Ranked>()
            .unwrap();
        for row in [&[][..], &[0.], &[0., 0., 0.]] {
            let before = allocations::count();
            for result in [ranked.predict_raw(row), ranked.predict(row)] {
                assert!(
                    matches!(result, Err(Error::RowWidthMismatch { expected: 2, actual }) if actual == row.len())
                );
            }
            assert_eq!(allocations::count(), before);
        }
    }
}

#[test]
fn preserves_model_validation_errors() {
    for text in [
        String::new(),
        model("regression", &[stump(0, 0., "1")]),
        model("regression", &[stump(2, 0., "0")]),
        model("multiclass", &[constant("1")]),
    ] {
        let Err(Error::Model(expected)) = text.parse::<Naive>() else {
            panic!("invalid test case")
        };
        let Err(Error::Model(actual)) = text.parse::<Ranked>() else {
            panic!("expected model error")
        };
        assert_eq!(actual.to_string(), expected.to_string());
    }
}
