"""Build static scorers for a selected case directory and run baselines once."""

from __future__ import annotations

from pathlib import Path

REGISTRY_ENV = "SPINNEY_BENCH_STATIC_REGISTRY"


def build_generator() -> Path:
    """Build the checkout's static_trees example once with registry input disabled."""
    raise NotImplementedError


def write_registry(directory: Path, generator: Path, output: Path,
                   block_trees: int | None = None) -> None:
    """Bind exact model snapshots to raw functions using only generator stdout."""
    raise NotImplementedError


def main() -> None:
    """Require --bench-dir, isolate temporary code and pass arguments after -- to Criterion."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
