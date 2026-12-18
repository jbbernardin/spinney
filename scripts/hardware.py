"""Generate, verify and benchmark the shared hardware inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Summary:
    """Criterion median divided by lleaves median, by dataset then engine."""

    machine: str
    run_id: str
    ratios: dict[str, dict[str, float]]


def write_manifest(root: Path) -> None:
    """Write SHA256SUMS for all four cases as hex, two spaces and relative path."""
    raise NotImplementedError


def verify(root: Path) -> None:
    """Raise ValueError for invalid inventory or hashes, excluding harness outputs."""
    raise NotImplementedError


def split_indices(size: int, seed: int) -> tuple[list[int], list[int]]:
    """Partition shuffled indices into training and at most 256 held-out rows."""
    raise NotImplementedError


def generate(root: Path) -> None:
    """Reuse the grid generator helpers, add diabetes and digits parity, then hash."""
    raise NotImplementedError


def summarize(markdown: str) -> Summary:
    """Read one complete harness report or raise ValueError for invalid data."""
    raise NotImplementedError


def benchmark(root: Path, machine: str) -> None:
    """Verify inputs, run Cargo twice and publish separate summaries for this host."""
    raise NotImplementedError


def main() -> None:
    """Dispatch generate, verify and benchmark commands for a local input directory."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
