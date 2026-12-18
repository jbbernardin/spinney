"""Generate, verify and benchmark the six compiled-engine hardware cases."""

from __future__ import annotations

from pathlib import Path

from scripts import hardware


def generate(root: Path, cache: Path, *, offline: bool = False) -> None:
    """Keep hardware.generate's four cases and add the two paired POWER cases.

    Use synthesize_benchmarks.generate with the verified UCI cache, then
    smooth the fit table with centered=True and write_case for the same
    evaluation count. Keep calibration and synthesis metadata, omit the
    donor and intermediate tables, and write a complete SHA256SUMS.
    """
    raise NotImplementedError


def verify(root: Path) -> dict[str, str]:
    """Return SHA-256 by relative path or raise ValueError for invalid inputs.

    Require the exact six-case inventory, regular files and unique hashes
    per path. Reject links, generated code and caches. Allow raw harness
    reports at the root after a run.
    """
    raise NotImplementedError


def summarize(markdown: str) -> hardware.Summary:
    """Validate one full native report and divide Criterion medians by lleaves.

    Require all eight baselines and generated for every dataset. Raise
    ValueError for missing, duplicate, inconsistent or invalid measurements.
    """
    raise NotImplementedError


def benchmark(root: Path, machine: str) -> None:
    """Run two native passes per private default, pool-all and mask registry.

    Bind model snapshots to verified digests. Require fresh matching reports
    and unchanged inputs before publishing paired ratios and the 0.10 target
    to GITHUB_STEP_SUMMARY or stdout. Preserve raw reports on failure.
    """
    raise NotImplementedError


def main() -> None:
    """Dispatch generate ROOT --cache DIR [--offline], verify ROOT or benchmark ROOT --machine HOST."""
    raise NotImplementedError


if __name__ == "__main__":
    main()
