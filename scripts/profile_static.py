"""Build and verify one profile-guided spinney_fixed library offline."""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

Rows = list[tuple[float, ...]]

ROOT = Path(__file__).resolve().parent.parent
NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
LIBRARY_FLAGS = ["--crate-name", "spinney_fixed", "--crate-type", "rlib",
                 "--edition=2024", "-O", "-Ccodegen-units=1"]

# Fixed driver source. Rows arrive on stdin as decimal f64 bit patterns, so no
# input data is ever formatted into code. Both entry points run so calibration
# also covers the objective transform.
DRIVER = """#![forbid(unsafe_code)]
use std::io::{BufRead, Write};

fn main() {
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("read row");
        let row: Vec<f64> = line
            .split(',')
            .map(|bits| f64::from_bits(bits.parse().expect("row bits")))
            .collect();
        let raw = spinney_fixed::predict_raw(&row).expect("row width");
        std::hint::black_box(spinney_fixed::predict(&row));
        writeln!(out, "{}", raw.to_bits()).expect("write score");
    }
}
"""


def run(cmd: list, **kwargs) -> subprocess.CompletedProcess:
    """Run a trusted tool without a shell and raise RuntimeError on failure."""
    result = subprocess.run([str(a) for a in cmd], capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise RuntimeError(f"{Path(str(cmd[0])).name} failed: {result.stderr or ''}".strip())
    return result


def parse_rows(path: Path, width: int) -> Rows:
    """Parse one CSV file of finite numeric vectors with exactly `width` columns."""
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split(",")
        if len(fields) != width:
            raise ValueError(f"{path.name}:{number}: expected {width} values")
        if not all(NUMBER.fullmatch(f.strip()) for f in fields):
            raise ValueError(f"{path.name}:{number}: expected decimal numbers")
        row = tuple(float(f) for f in fields)
        if not all(math.isfinite(x) for x in row):
            raise ValueError(f"{path.name}:{number}: values must be finite")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path.name}: no rows")
    return rows


def read_inputs(case: Path, width: int) -> tuple[Rows, Rows]:
    """Return evaluation and calibration rows, raising ValueError for invalid splits.

    Require two nonempty, disjoint sets of finite vectors of the model width.
    Preserve row order and frequency. Signed zeros compare equal for overlap.
    """
    evaluation = parse_rows(case / "rows.csv", width)
    calibration = parse_rows(case / "calibration.csv", width)
    # Float equality and hashing treat -0.0 and 0.0 as the same value.
    if set(evaluation) & set(calibration):
        raise ValueError("calibration.csv shares feature vectors with rows.csv")
    return evaluation, calibration


def score(library: Path, rows: Rows, profile_dir: Optional[Path] = None) -> list[int]:
    """Link a temporary driver and return one raw u64 bit pattern per input.

    Pass rows as data. Link the profiling runtime only for calibration.
    """
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        source = temp / "driver.rs"
        source.write_text(DRIVER)
        exe = temp / f"driver{'.exe' if os.name == 'nt' else ''}"
        cmd = ["rustc", "--edition=2024", "-O", source,
               "--extern", f"spinney_fixed={library}", "-o", exe]
        env = None
        if profile_dir is not None:
            cmd.append(f"-Cprofile-generate={profile_dir}")
            env = {**os.environ, "LLVM_PROFILE_FILE": str(profile_dir / "calibration-%p.profraw")}
        run(cmd, cwd=ROOT)
        data = "".join(
            ",".join(str(struct.unpack("<Q", struct.pack("<d", x))[0]) for x in row) + "\n"
            for row in rows
        )
        output = run([exe], cwd=temp, input=data, env=env).stdout.split()
    if len(output) != len(rows):
        raise RuntimeError(f"driver returned {len(output)} scores for {len(rows)} rows")
    return [int(bits) for bits in output]


def model_width(generated: str) -> int:
    """Use the feature count in the static_trees module we will compile."""
    match = re.search(r"^//! Features: ([0-9]+)[.] Trees: [0-9]+[.]$", generated, re.MULTILINE)
    if match is None:
        raise ValueError("static_trees did not report the model dimensions")
    return int(match[1])


def compile_library(source: Path, output: Path, *flags: str) -> Path:
    """Compile generated source as the spinney_fixed rlib at `output`."""
    output.parent.mkdir()
    run(["rustc", *LIBRARY_FLAGS, *flags, source, "-o", output], cwd=ROOT)
    return output


def publish(library: Path, output: Path) -> None:
    """Atomically replace `output` with `library`, keeping the built file's mode.

    Create missing parent directories of `output`.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(library, temp)
        shutil.copymode(library, temp)
        os.replace(temp, output)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def build(case: Path, output: Path, llvm_profdata: Path,
          *, pool: Optional[str] = None, metadata: Optional[str] = None) -> None:
    """Generate from model.txt, train on calibration and publish after bit checks.

    Optional metadata identifies the same crate across all three builds.
    Use trusted checkout tools and private temporary build paths. Raise ValueError
    on invalid input or a verification mismatch, preserving any existing output.
    """
    case = case.resolve()
    # Execute exactly the path that was checked, never a PATH lookup.
    llvm_profdata = Path(llvm_profdata).resolve()
    if case in llvm_profdata.parents:
        raise ValueError("refusing to run llvm-profdata from the case directory")
    if not llvm_profdata.is_file():
        raise ValueError(f"{llvm_profdata} is not a file")
    inputs = {(case / name).resolve() for name in ("model.txt", "rows.csv", "calibration.csv")}
    if output.resolve() in inputs:
        raise ValueError("refusing to overwrite a case input with the output")
    model = case / "model.txt"
    options = [] if pool is None else ["--pool", pool]
    try:
        generated = run(["cargo", "run", "--offline", "--quiet",
                         "--manifest-path", ROOT / "Cargo.toml",
                         "--example", "static_trees", "--", *options, model], cwd=ROOT).stdout
    except RuntimeError as error:
        raise ValueError(f"cannot generate scorer from model.txt: {error}") from error
    evaluation, calibration = read_inputs(case, model_width(generated))

    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        source = temp / "spinney_fixed.rs"
        source.write_text(generated)
        name = "libspinney_fixed.rlib"
        crate = [] if metadata is None else [f"-Cmetadata={metadata}"]

        plain = compile_library(source, temp / "plain" / name, *crate)
        expected = score(plain, evaluation)

        profiles = temp / "profiles"
        profiles.mkdir()
        instrumented = compile_library(source, temp / "instrumented" / name, *crate,
                                       f"-Cprofile-generate={profiles}")
        score(instrumented, calibration, profiles)
        if not any(profiles.glob("*.profraw")):
            raise RuntimeError("calibration run wrote no profile data")
        merged = temp / "merged.profdata"
        run([llvm_profdata, "merge", "-o", merged, profiles], cwd=temp)

        profiled = compile_library(source, temp / "profiled" / name, *crate,
                                   f"-Cprofile-use={merged}")
        if score(profiled, evaluation) != expected:
            raise ValueError("profiled library differs from unprofiled raw scores")
        publish(profiled, output)


def find_llvm_profdata() -> Path:
    """Locate llvm-profdata shipped with the active rustc's llvm-tools-preview."""
    sysroot = run(["rustc", "--print", "sysroot"], cwd=ROOT).stdout.strip()
    host = next(line.split(":", 1)[1].strip()
                for line in run(["rustc", "-vV"], cwd=ROOT).stdout.splitlines()
                if line.startswith("host:"))
    tool = Path(sysroot) / "lib" / "rustlib" / host / "bin" / "llvm-profdata"
    if os.name == "nt":
        tool = tool.with_suffix(".exe")
    if not tool.is_file():
        raise RuntimeError(f"{tool} not found; run `rustup component add llvm-tools-preview` "
                           "or pass --llvm-profdata")
    return tool


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI options, locate matching tools and return zero on success."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True,
                        help="directory with model.txt, rows.csv and calibration.csv")
    parser.add_argument("--output", type=Path, required=True,
                        help="path of the published libspinney_fixed.rlib")
    parser.add_argument("--llvm-profdata", type=Path,
                        help="llvm-profdata matching rustc's LLVM (default: rustup llvm-tools)")
    parser.add_argument("--pool", choices=("all", "leaves", "thresholds"),
                        help="pool selected constants in the generated scorer")
    args = parser.parse_args(argv)
    try:
        build(args.case, args.output, args.llvm_profdata or find_llvm_profdata(), pool=args.pool)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
