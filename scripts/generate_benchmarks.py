"""Generate local LightGBM benchmark models and input rows under target/."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ModelSpec:
    """Dimensions of one synthetic benchmark model."""

    trees: int
    leaves: int
    features: int


def model_grid() -> Iterable[ModelSpec]:
    """Yield every synthetic model shape exactly once."""
    raise NotImplementedError("enumerate the benchmark grid")


def generate(output: Path) -> None:
    """Write the synthetic grid and one public tabular workload with model,
    input rows and case metadata for each. Load training dependencies lazily.
    """
    raise NotImplementedError("generate local benchmark inputs")


if __name__ == "__main__":
    generate(Path("target/benchmarks"))
