//! A single split can eliminate several complete mask words in a narrow block.
mod common;

use spinney::{Naive, Predictor};

#[test]
fn root_clears_three_full_words_and_one_partial_word() {
    // The root splits on y. Its left subtree is a chain on x. With only
    // one y threshold the root keeps its original orientation. Selecting
    // the right leaf must clear bits 0 through 192, regardless of x.
    let field = |items: Vec<i32>| {
        items
            .into_iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let tree = common::tree(
        &field([vec![1], vec![0; 192]].concat()),
        &field((0..=192).collect()),
        &field(vec![2; 193]),
        &field(std::iter::once(1).chain((-192..=-1).rev()).collect()),
        &field(std::iter::once(-194).chain(2..=192).chain([-193]).collect()),
        &field((0..194).collect()),
    );
    let text = common::model("regression", &[tree]);
    let scorer = text.parse::<spinney::Scorer>().unwrap();
    let naive = text.parse::<Naive>().unwrap();
    for x in 0..=193 {
        for y in [0., 1.] {
            let row = [f64::from(x), y];
            let expected = naive.predict_raw(&row).unwrap();
            if y == 1. {
                assert_eq!(expected, 193.);
            }
            assert_eq!(
                scorer.predict_raw(&row).unwrap().to_bits(),
                expected.to_bits()
            );
        }
    }
}
