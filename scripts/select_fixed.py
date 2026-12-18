"""Select a compiled spinney_fixed scorer using calibration rows only."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

if __package__:
    from . import profile_static
else:
    import profile_static

Rows = profile_static.Rows
Timings = dict[str, list[float]]


def measure(engine: str, library: Path, rows: Rows, rounds: int) -> list[float]:
    """Return ns per raw prediction for each round on selector rows.

    Link the same safe Rust driver separately to each library. Warm up first,
    then time repeated single-row calls inside Rust with black_box on inputs
    and outputs. Keep I/O, parsing and validation outside the timed loop.
    """
    raise NotImplementedError


def choose(timings: Timings) -> str:
    """Return the lowest median engine, breaking ties by engine name."""
    raise NotImplementedError


def select(case: Path, out: Path, rounds: int = 7,
           llvm_profdata: Optional[Path] = None) -> None:
    """Build from a private model snapshot and publish a verified winner.

    Use profile_static for checkout commands, input validation, compilation,
    optional pooled PGO and raw bit checks. Reserve evaluation for the final
    check after choose(). Reject invalid inputs, counts, existing output or
    score mismatches with ValueError. Propagate unexpected tool failures.
    """
    raise NotImplementedError


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse the documented CLI and report errors with nonzero status."""
    raise NotImplementedError


if __name__ == "__main__":
    raise SystemExit(main())
