#[path = "support/reference.rs"]
mod reference;

#[test]
fn naive_matches_lightgbm() {
    reference::check_fixtures::<spinney::Naive>();
}
