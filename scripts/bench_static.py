"""Build static scorers for a selected case directory and run baselines once.

Usage: python3 scripts/bench_static.py --bench-dir DIR [--block-trees N | --mask] [-- CRITERION_ARGS...]

The driver compiles the selected checkout example, runs it once per case
on a private copy of that case's model.txt, writes a temporary Rust registry
binding each case directory to its exact model bytes, its generated predict_raw
and a fresh private lleaves cache, and runs
`cargo bench --bench baselines` with SPINNEY_BENCH_DIR and the registry set.
Only generator stdout and escaped bytes enter the registry. No file in a case
directory is executed or compiled. See docs/bench-static.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REGISTRY_ENV = "SPINNEY_BENCH_STATIC_REGISTRY"
ROOT = Path(__file__).resolve().parents[1]


class DriverError(Exception):
    """A failure reported to the user without a traceback."""


def build_generator(*, mask: bool = False) -> Path:
    """Build the selected checkout example once with registry input disabled."""
    example = "mask_trees" if mask else "static_trees"
    env = {k: v for k, v in os.environ.items() if k != REGISTRY_ENV}
    result = subprocess.run(
        ["cargo", "build", "--release", "--example", example,
         "--message-format=json-render-diagnostics"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise DriverError(f"building the {example} example failed")
    for line in result.stdout.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (isinstance(item, dict) and item.get("reason") == "compiler-artifact"
                and item.get("target", {}).get("name") == example
                and item.get("executable")):
            return Path(item["executable"])
    raise DriverError(f"cargo did not report a {example} executable")


def case_dirs(directory: Path) -> list[Path]:
    """List case subdirectories the same way the baselines harness does."""
    return sorted(p for p in directory.iterdir() if p.is_dir() and (p / "case.json").exists())


def rust_bytes(data: bytes) -> str:
    """Render bytes as a Rust byte string literal using only printable ASCII."""
    body = "".join(
        chr(b) if 0x20 <= b < 0x7F and b not in b'"\\' else f"\\x{b:02x}" for b in data)
    return f'b"{body}"'


def rust_str(text: str) -> str:
    """Render text as a Rust string literal using only printable ASCII."""
    out = []
    for c in text:
        if 0xD800 <= ord(c) <= 0xDFFF:
            raise DriverError(f"{text!r} is not valid Unicode")
        out.append(c if c.isascii() and (c.isalnum() or c in " ,.:-_=/") else f"\\u{{{ord(c):x}}}")
    return '"' + "".join(out) + '"'


def write_registry(directory: Path, generator: Path, output: Path,
                   block_trees: int | None = None, *,
                   models: dict[str, str] | None = None, pool: str | None = None) -> None:
    """Bind each case directory to its exact model snapshot, the raw function
    generated from it and a fresh lleaves cache, using only generator stdout.

    When `models` maps case names to SHA-256 digests, every case must be listed
    and each snapshot must match its digest before the generator runs.
    Forward pool to static_trees and record the option in the settings."""
    options = [] if block_trees is None else ["--block-trees", str(block_trees)]
    if pool is not None:
        options += ["--pool", pool]
    settings = ("static_trees " + " ".join(options)) if options else "static_trees defaults"
    if generator.stem == "mask_trees":
        settings = "mask_trees"
    snapshot = output.parent / "model.txt"
    entries, modules = [], []
    cases = case_dirs(directory)
    if models is not None and {p.name for p in cases} != set(models):
        raise DriverError("case directories differ from the verified model set")
    for index, case in enumerate(cases):
        if case.is_symlink():
            raise DriverError(f"case directory cannot be a symlink: {case}")
        try:
            model = (case / "model.txt").read_bytes()
        except OSError as err:
            raise DriverError(f"cannot read model in {case}: {err}") from err
        if models is not None and models.get(case.name) != hashlib.sha256(model).hexdigest():
            raise DriverError(f"model in {case.name!r} does not match its verified digest")
        # Generate from a private copy so the registered bytes are exactly
        # the bytes the generator read.
        snapshot.write_bytes(model)
        result = subprocess.run([generator, *options, snapshot],
                                stdout=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise DriverError(f"{generator.stem} failed for case {case.name!r}")
        # Never reuse native lleaves artifacts stored in a case directory.
        cache = output.parent / "lleaves" / str(index)
        entries.append(
            f"    GeneratedCase {{\n        case_dir: {rust_str(str(case.resolve()))},\n"
            f"        model: {rust_bytes(model)},\n"
            f"        lleaves_cache: {rust_str(str(cache))},\n"
            f"        raw: static_case_{index}::predict_raw,\n    }},\n")
        modules.append(f"#[allow(dead_code, clippy::all)]\nmod static_case_{index} {{\n"
                       f"{result.stdout}\n}}\n")
    snapshot.unlink(missing_ok=True)
    output.write_text(
        "// Generated by scripts/bench_static.py for one benchmark run. Do not edit.\n"
        f"const STATIC_SETTINGS: Option<&str> = Some({rust_str(settings)});\n"
        "static STATIC_CASES: &[GeneratedCase] = &[\n"
        + "".join(entries) + "];\n" + "".join(modules))


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split driver options from the Criterion arguments after `--`."""
    if "--" in argv:
        split = argv.index("--")
        own, criterion = argv[:split], argv[split:]
    else:
        own, criterion = argv, []
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bench-dir", required=True, type=Path,
                        help="directory of small benchmark cases")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mask", action="store_true",
                      help="generate rank masks for fixed models with at most 32 leaves per tree")
    mode.add_argument("--block-trees", type=int, metavar="N",
                        help="forwarded to static_trees only when given")
    args = parser.parse_args(own)
    if not args.bench_dir.is_dir():
        parser.error(f"bench dir {args.bench_dir} does not exist")
    if not case_dirs(args.bench_dir):
        parser.error(f"bench dir {args.bench_dir} has no case subdirectories")
    if args.block_trees is not None and args.block_trees <= 0:
        parser.error("--block-trees must be positive")
    return args, criterion


def main() -> None:
    """Require --bench-dir, isolate temporary code and pass arguments after -- to Criterion."""
    try:
        args, criterion = parse_args(sys.argv[1:])
        bench_dir = args.bench_dir.resolve()
        generator = build_generator(mask=args.mask)
        with tempfile.TemporaryDirectory(prefix="spinney-static-") as scratch:
            registry = Path(scratch) / "registry.rs"
            write_registry(bench_dir, generator, registry, args.block_trees)
            env = dict(os.environ, SPINNEY_BENCH_DIR=str(bench_dir),
                       **{REGISTRY_ENV: str(registry)})
            code = subprocess.run(["cargo", "bench", "--bench", "baselines", *criterion],
                                  cwd=ROOT, env=env).returncode
    except (DriverError, OSError) as err:
        sys.exit(f"bench_static: {err}")
    sys.exit(code)


if __name__ == "__main__":
    main()
