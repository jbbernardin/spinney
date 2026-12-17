#[path = "support/reference.rs"]
mod reference;

#[test]
fn matches_lightgbm_on_every_fixture() {
    reference::check_fixtures::<spinney::Scorer>();
}
