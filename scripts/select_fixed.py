"""Select a compiled spinney_fixed scorer using calibration rows only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import struct
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

if __package__:
    from . import profile_static
else:
    import profile_static

Rows = profile_static.Rows
Timings = dict[str, list[float]]

NAME = "libspinney_fixed.rlib"
GENERATORS = {"plain": ("static_trees", []),
              "pool": ("static_trees", ["--pool", "all"]),
              "mask": ("mask_trees", [])}
# Generator errors that mean the model is outside mask_trees' documented limits.
MASK_LIMITS = ("mask_trees supports at most", "mask and leaf entries")

# Fixed timing driver, linked separately to each candidate library. Rows arrive
# on stdin as decimal f64 bit patterns. The first pass warms up and sizes each
# round to about 50 ms; each round then prints nanoseconds per raw prediction.
DRIVER = """#![forbid(unsafe_code)]
use std::hint::black_box;
use std::io::Read;
use std::time::{Duration, Instant};

fn pass(rows: &[Vec<f64>]) {
    for row in rows {
        black_box(spinney_fixed::predict_raw(black_box(row.as_slice())));
    }
}

fn main() {
    let rounds: u32 = std::env::args().nth(1).and_then(|a| a.parse().ok()).expect("rounds");
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).expect("read rows");
    let rows: Vec<Vec<f64>> = text
        .lines()
        .map(|line| line.split(',').map(|b| f64::from_bits(b.parse().expect("row bits"))).collect())
        .collect();
    assert!(rows.iter().all(|row| spinney_fixed::predict_raw(row).is_some()), "row width");
    let start = Instant::now();
    let mut passes = 0u32;
    while passes == 0 || start.elapsed() < Duration::from_millis(50) {
        pass(&rows);
        passes += 1;
    }
    let calls = f64::from(passes) * rows.len() as f64;
    for _ in 0..rounds {
        let start = Instant::now();
        for _ in 0..passes {
            pass(&rows);
        }
        println!("{}", start.elapsed().as_nanos() as f64 / calls);
    }
}
"""


def measure(engine: str, library: Path, rows: Rows, rounds: int) -> list[float]:
    """Return ns per raw prediction for each round on selector rows.

    Link the same safe Rust driver separately to each library. Warm up first,
    then time repeated single-row calls inside Rust with black_box on inputs
    and outputs. Keep I/O, parsing and validation outside the timed loop.
    """
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        source = temp / "timer.rs"
        source.write_text(DRIVER)
        exe = temp / f"timer{'.exe' if os.name == 'nt' else ''}"
        profile_static.run(["rustc", "--edition=2024", "-O", source,
                            "--extern", f"spinney_fixed={library}", "-o", exe],
                           cwd=profile_static.ROOT)
        data = "".join(",".join(str(struct.unpack("<Q", struct.pack("<d", x))[0]) for x in row)
                       + "\n" for row in rows)
        output = profile_static.run([exe, rounds], cwd=temp, input=data).stdout.split()
    if len(output) != rounds:
        raise RuntimeError(f"{engine} timer returned {len(output)} rounds, expected {rounds}")
    return [float(ns) for ns in output]


def choose(timings: Timings) -> str:
    """Return the lowest median engine, breaking ties by engine name."""
    return min(timings, key=lambda name: (statistics.median(timings[name]), name))


def generate(example: str, options: list[str], model: Path) -> str:
    """Run a trusted checkout generator offline on the private model snapshot."""
    root = profile_static.ROOT
    return profile_static.run(["cargo", "run", "--offline", "--quiet",
                               "--manifest-path", root / "Cargo.toml",
                               "--example", example, "--", *options, model], cwd=root).stdout


def write_rows(path: Path, rows: Rows) -> None:
    """Write rows as decimal CSV that parses back to the same floats."""
    path.write_text("".join(",".join(map(repr, row)) + "\n" for row in rows))


def select(case: Path, out: Path, rounds: int = 7,
           llvm_profdata: Optional[Path] = None) -> None:
    """Build from a private model snapshot and publish a verified winner.

    Use profile_static for checkout commands, input validation, compilation,
    optional pooled PGO and raw bit checks. Reserve evaluation for the final
    check after choose(). Reject invalid inputs, counts, existing output or
    score mismatches with ValueError. Propagate unexpected tool failures.
    """
    if not 1 <= rounds <= 2**32 - 1 or rounds % 2 == 0:
        raise ValueError("rounds must be a positive odd number fitting in u32")
    case = case.resolve()
    if out.exists():
        raise ValueError(f"{out} already exists")
    if llvm_profdata is not None:
        llvm_profdata = Path(llvm_profdata).resolve()
        if case in llvm_profdata.parents:
            raise ValueError("refusing to run llvm-profdata from the case directory")
        if not llvm_profdata.is_file():
            raise ValueError(f"{llvm_profdata} is not a file")
    original = (case / "model.txt").read_bytes()

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        snapshot = temp / "case"
        snapshot.mkdir()
        model = snapshot / "model.txt"
        model.write_bytes(original)

        sources = {}
        try:
            sources["plain"] = generate(*GENERATORS["plain"], model)
        except RuntimeError as error:
            raise ValueError(f"cannot generate scorer from model.txt: {error}") from error
        evaluation, calibration = profile_static.read_inputs(
            case, profile_static.model_width(sources["plain"]))
        if len(calibration) < 2:
            raise ValueError("calibration.csv needs at least two rows")
        half = len(calibration) // 2
        train, selector = calibration[:half], calibration[half:]
        if set(train) & set(selector):
            raise ValueError("calibration halves share feature vectors")

        sources["pool"] = generate(*GENERATORS["pool"], model)
        try:
            sources["mask"] = generate(*GENERATORS["mask"], model)
        except RuntimeError as error:
            if not any(limit in str(error) for limit in MASK_LIMITS):
                raise
            print(f"skipping mask: {error}", file=sys.stderr)

        libraries = {}
        for name, generated in sources.items():
            source = temp / f"{name}.rs"
            source.write_text(generated)
            libraries[name] = profile_static.compile_library(source, temp / name / NAME)
        if llvm_profdata is not None:
            write_rows(snapshot / "calibration.csv", train)
            write_rows(snapshot / "rows.csv", selector)
            libraries["pgo"] = temp / "pgo" / NAME
            profile_static.build(snapshot, libraries["pgo"], llvm_profdata, pool="all")

        expected = profile_static.score(libraries["plain"], selector)
        for name, library in libraries.items():
            if name != "plain" and profile_static.score(library, selector) != expected:
                raise ValueError(f"{name} raw scores differ from plain on selector rows")

        timings = {name: measure(name, library, selector, rounds)
                   for name, library in libraries.items()}
        selected = choose(timings)

        winner = libraries[selected]
        held_out = profile_static.score(libraries["plain"], evaluation)
        if selected != "plain" and profile_static.score(winner, evaluation) != held_out:
            raise ValueError(f"{selected} raw scores differ from plain on held-out rows")

        rustc = profile_static.run(["rustc", "--version"], cwd=profile_static.ROOT).stdout.strip()
        flags = profile_static.LIBRARY_FLAGS + (["-Cprofile-use"] if selected == "pgo" else [])
        decision = {"model_sha256": hashlib.sha256(original).hexdigest(),
                    "timings_ns": timings, "selected": selected,
                    "rustc": rustc, "flags": flags}

        # Stage both files, then move the directory into place in one step.
        out.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}."))
        try:
            shutil.copyfile(winner, staging / NAME)
            shutil.copymode(winner, staging / NAME)
            (staging / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
            if out.exists():
                raise ValueError(f"{out} already exists")
            staging.rename(out)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse the documented CLI and report errors with nonzero status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True,
                        help="directory with model.txt, rows.csv and calibration.csv")
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for libspinney_fixed.rlib and decision.json")
    parser.add_argument("--rounds", type=int, default=7,
                        help="positive odd number of timing rounds (default 7)")
    parser.add_argument("--llvm-profdata", type=Path,
                        help="also try pooled PGO with this trusted llvm-profdata")
    args = parser.parse_args(argv)
    try:
        select(args.case, args.out, args.rounds, args.llvm_profdata)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
