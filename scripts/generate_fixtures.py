"""Generate the small LightGBM reference corpus with LightGBM 4.6.0 and NumPy.

For each named case, write model.txt (Booster.save_model), inputs.csv
(one row per prediction, in model feature order), raw.csv and transformed.csv
(one score per line). CSV files are headerless, comma-separated and round-trip
float64 values. Use nan, inf and -inf for nonfinite inputs.

Regeneration must reproduce the checked-in files. Include regression and
binary splits, a constant tree and a 255-leaf tree. Exercise NaN at splits
of all three missing types, zero at a Zero split, both infinities and exact
threshold equality. Run this script directly to refresh tests/fixtures.
"""

from pathlib import Path


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def generate_fixtures(output_dir: Path = FIXTURES) -> None:
    """Train small models and write cases and official predictions under output_dir."""
    raise NotImplementedError("ticket 2 fixture generation")


if __name__ == "__main__":
    generate_fixtures()
