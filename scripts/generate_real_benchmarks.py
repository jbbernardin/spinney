"""Generate opt-in numerical UCI workloads separately from the default grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

if __package__:
    from . import generate_benchmarks
else:
    import generate_benchmarks


@dataclass(frozen=True)
class Source:
    """Pinned UCI archive, cached under its original filename."""

    uci_id: int
    filename: str
    sha256: str


@dataclass(frozen=True)
class Dataset:
    """One named numerical table in an archive, with the target last."""

    name: str
    source: Source
    member: str
    objective: str
    features: int


@dataclass(frozen=True)
class Row:
    """One finite feature vector and its numerical target."""

    features: tuple[float, ...]
    target: float


@dataclass
class Split:
    """Three nonempty partitions with no shared feature tuples."""

    train: list[Row]
    evaluation: list[Row]
    calibration: list[Row]


def datasets() -> tuple[Dataset, ...]:
    """Describe banknote, red wine, white wine and power plant in stable order."""
    raise NotImplementedError


def archive_bytes(source: Source, cache: Path, offline: bool) -> bytes:
    """Verify cached or newly fetched bytes before use. Never fetch offline.

    Use urllib.request.urlopen on a cache miss. Raise ValueError on a digest
    mismatch and FileNotFoundError on an offline miss, naming the archive.
    """
    raise NotImplementedError


def read_rows(dataset: Dataset, archive: bytes) -> list[Row]:
    """Read only the named ZIP member in memory. Use the first XLSX sheet.

    Reject missing members, empty tables, malformed rows, nonfinite values
    and invalid binary labels with ValueError. Load openpyxl lazily and
    report its absence with RuntimeError.
    """
    raise NotImplementedError


def split_rows(rows: Sequence[Row], seed: int) -> Split:
    """Partition all rows by shuffled feature groups, with at most 256 eval rows.

    Raise ValueError if three disjoint nonempty partitions are impossible.
    """
    raise NotImplementedError


def train(rows: Sequence[Row], *, objective: str, trees: int, leaves: int, seed: int) -> Any:
    """Train a seeded LightGBM booster using only training rows and lazy imports."""
    raise NotImplementedError


def generate(output: Path, cache: Path, offline: bool) -> None:
    """Use generate_benchmarks._write_case for 32/15 and 100/31 per dataset.

    Reuse one split per dataset. Add headerless calibration.csv to each case
    and list case directories and source provenance in manifest.json.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Parse required --cache, optional --offline and --output (target/real-benchmarks).

    Return zero on success. Report expected failures to stderr with nonzero
    status. Standard argparse exits are also supported.
    """
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
