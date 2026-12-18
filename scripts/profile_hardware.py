"""Compare pool-all PGO with native baselines on the hardware runners.

Run python -m scripts.profile_hardware generate INPUTS --cache CACHE once.
On each host run verify INPUTS, then benchmark INPUTS --machine HOST --out OUT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from scripts import hardware, profile_static


def training_rows(root: Path) -> dict[str, profile_static.Rows]:
    """Recover the four hardware training splits keyed by case directory."""
    raise NotImplementedError


def generate_power(root: Path, cache: Path) -> None:
    """Stage only real and centered POWER cases, using centered smoothing and write_case.

    Use synthesize_benchmarks in scratch space. Keep just the three harness files
    and calibration.csv per case, with the real model and calibration shared.
    """
    raise NotImplementedError


def generate(root: Path, cache: Path) -> None:
    """Generate hardware inputs once, filter held-out vectors from calibration,
    add POWER and seal the six cases with SHA256SUMS.
    """
    raise NotImplementedError


def verify(root: Path) -> dict[str, str]:
    """Return relative paths and digests or raise ValueError on invalid inputs.

    Require exact inventory, no links or caches, disjoint numeric splits and
    identical POWER models and calibration. Accept no case-provided code.
    """
    raise NotImplementedError


def registry_env(root: Path, scratch: Path, expected: dict[str, str]) -> dict[str, str]:
    """Build one pool-all rlib per distinct verified model from private snapshots.

    Include every paired evaluation in verification. Return Cargo environment
    overrides for a private GeneratedCase registry, caches and external crates.
    """
    raise NotImplementedError


def summarize(markdown: str) -> hardware.Summary:
    """Validate a complete six-case report and divide Criterion medians by lleaves.

    Raise ValueError for ambiguous, missing or invalid results.
    """
    raise NotImplementedError


def benchmark(root: Path, machine: str, out: Path) -> None:
    """Verify inputs and run two short native cycles with a shared private registry.

    Save both raw reports and ratios.json keyed by run ID, dataset and engine.
    Check report provenance and input integrity before publishing ratios.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch generate, verify or benchmark and return the process status."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
