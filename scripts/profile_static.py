"""Build and verify one profile-guided spinney_fixed library offline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

Rows = list[tuple[float, ...]]


def read_inputs(case: Path, width: int) -> tuple[Rows, Rows]:
    """Return evaluation and calibration rows, raising ValueError for invalid splits.

    Require two nonempty, disjoint sets of finite vectors of the model width.
    Preserve row order and frequency. Signed zeros compare equal for overlap.
    """
    raise NotImplementedError


def score(library: Path, rows: Rows, profile_dir: Optional[Path] = None) -> list[int]:
    """Link a temporary driver and return one raw u64 bit pattern per input.

    Pass rows as data. Link the profiling runtime only for calibration.
    """
    raise NotImplementedError


def build(case: Path, output: Path, llvm_profdata: Path) -> None:
    """Generate from model.txt, train on calibration and publish after bit checks.

    Use trusted checkout tools and private temporary build paths. Raise ValueError
    on invalid input or a verification mismatch, preserving any existing output.
    """
    raise NotImplementedError


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI options, locate matching tools and return zero on success."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
