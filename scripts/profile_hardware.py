"""Compare pool-all PGO with native baselines on the hardware runners.

Run python -m scripts.profile_hardware generate INPUTS --cache CACHE once.
On each host run verify INPUTS, then benchmark INPUTS --machine HOST --out OUT.
See docs/profile-hardware.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Sequence

from scripts import bench_static, hardware, profile_static
from scripts import generate_benchmarks as grid

POWER = ("power_plant_real", "power_plant_centered")
CASE_DIRS = (*hardware.CASE_DIRS, *POWER)
DATASETS = (*hardware.DATASETS, *POWER)
ENGINES = (*hardware.ENGINES, hardware.GENERATED)
FILES = ("case.json", "model.txt", "rows.csv", "calibration.csv")
INVENTORY = frozenset(f"{case}/{name}" for case in CASE_DIRS for name in FILES)
# Bounds the artifact size. Profiles need coverage, not every training row.
MAX_CALIBRATION = 1024
SETTINGS = "profile_static --pool all"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _width(case: Path) -> int:
    """Return the feature count recorded in case.json."""
    try:
        meta = json.loads((case / "case.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ValueError(f"cannot read {case.name}/case.json: {err}") from err
    width = meta.get("features") if isinstance(meta, dict) else None
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"{case.name}/case.json needs a positive integer feature count")
    return width


def training_rows(root: Path) -> dict[str, profile_static.Rows]:
    """Recover the four hardware training splits keyed by case directory.

    Regenerate each split with the seeds hardware.generate used and require the
    matching held-out split to equal the rows.csv already in `root`.
    """
    _, np, datasets = grid._load_training_deps()
    x_train, _, x_eval = grid._make_synthetic_data(np, 200)
    cancer = np.asarray(datasets.load_breast_cancer(as_frame=False).data, dtype=np.float64)
    order = np.random.default_rng(grid.SEED).permutation(len(cancer))
    cut = int(len(cancer) * 0.8)
    splits = {
        "breast_cancer_wisconsin": (cancer[order[:cut]], cancer[order[cut:]]),
        "synthetic_t100_l31_f200": (x_train, x_eval),
    }
    for name, data in (("diabetes", datasets.load_diabetes().data),
                       ("digits", datasets.load_digits().data)):
        x = np.asarray(data, dtype=np.float64)
        train, held_out = hardware.split_indices(len(x), grid.SEED)
        splits[name] = (x[train], x[held_out])
    result = {}
    for case, (train, held_out) in splits.items():
        rows = [tuple(row) for row in held_out.tolist()]
        if rows != profile_static.parse_rows(root / case / "rows.csv", _width(root / case)):
            raise ValueError(f"regenerated held-out rows differ from {case}/rows.csv")
        result[case] = [tuple(row) for row in train.tolist()]
    return result


def generate_power(root: Path, cache: Path, *, offline: bool = False) -> str:
    """Stage only real and centered POWER cases, using centered smoothing and write_case.

    Use synthesize_benchmarks in scratch space. Keep just the three harness files
    and calibration.csv per case, with the real model and calibration shared.
    """
    # Generation-only dependencies stay out of verify and benchmark hosts.
    import numpy as np
    from scripts import smooth_power, synthesize_benchmarks as synth

    with tempfile.TemporaryDirectory(prefix="spinney-power-") as scratch:
        out = Path(scratch) / "synthesized"
        synth.generate(out, cache, offline, synth.SEED)
        real = out / "cases" / POWER[0]
        metadata = (out / "manifest.json").read_text(encoding="utf-8")
        count = json.loads(metadata)["real_rows"]
        fit = np.loadtxt(out / "fit.csv", delimiter=",", ndmin=2)
        rows = smooth_power.smooth(fit, count, synth.SEED, centered=True)
        centered = Path(scratch) / POWER[1]
        smooth_power.write_case(real, centered, rows, synth.SEED, True)
        for source, name in ((real, POWER[0]), (centered, POWER[1])):
            (root / name).mkdir(parents=True)
            for file in FILES:
                shutil.copyfile(source / file, root / name / file)
        return metadata


def _write_manifest(root: Path) -> None:
    lines = [f"{_digest((root / relative).read_bytes())}  {relative}\n"
             for relative in sorted(INVENTORY)]
    (root / hardware.MANIFEST).write_bytes("".join(lines).encode())


def generate(root: Path, cache: Path, *, offline: bool = False) -> str:
    """Generate hardware inputs once, filter held-out vectors from calibration,
    add POWER and seal the six cases with SHA256SUMS.
    """
    hardware.generate(root)
    training = training_rows(root)
    for case in hardware.CASE_DIRS:
        held_out = set(profile_static.parse_rows(root / case / "rows.csv", _width(root / case)))
        # Float equality treats -0.0 and 0.0 as one vector, like read_inputs.
        calibration = [row for row in training[case] if row not in held_out][:MAX_CALIBRATION]
        if not calibration:
            raise ValueError(f"{case} has no training rows outside its held-out set")
        grid._write_rows_csv(root / case / "calibration.csv", calibration)
    metadata = generate_power(root, cache, offline=True) if offline else generate_power(root, cache)
    _write_manifest(root)
    verify(root)
    return metadata


def verify(root: Path) -> dict[str, str]:
    """Return relative paths and digests or raise ValueError on invalid inputs.

    Require exact inventory, no links or caches, disjoint numeric splits and
    identical POWER models and calibration. Accept no case-provided code.
    """
    manifest = root / hardware.MANIFEST
    if root.is_symlink() or manifest.is_symlink():
        raise ValueError("input root and manifest must not be symlinks")
    try:
        text = manifest.read_bytes().decode()
    except (OSError, UnicodeDecodeError) as err:
        raise ValueError(f"cannot read {manifest}: {err}") from err
    expected: dict[str, str] = {}
    for line in text.splitlines():
        match = hardware.LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"malformed manifest line: {line!r}")
        digest, relative = match.groups()
        if relative not in INVENTORY or relative in expected:
            raise ValueError(f"unexpected or duplicate manifest entry: {relative}")
        expected[relative] = digest
    if set(expected) != INVENTORY:
        raise ValueError(f"manifest misses {sorted(INVENTORY - set(expected))}")

    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError(f"input tree contains a symlink: {relative}")
        allowed = relative in CASE_DIRS if path.is_dir() else (
            relative in INVENTORY or relative == hardware.MANIFEST)
        if not allowed:
            raise ValueError(f"unexpected input entry: {relative}")
    for relative, digest in expected.items():
        path = root / relative
        if not path.is_file() or _digest(path.read_bytes()) != digest:
            raise ValueError(f"missing or changed input file: {relative}")

    for case, dataset in zip(CASE_DIRS, DATASETS):
        meta = json.loads((root / case / "case.json").read_text(encoding="utf-8"))
        if meta.get("dataset") != dataset:
            raise ValueError(f"{case}/case.json must name dataset {dataset}")
        profile_static.read_inputs(root / case, _width(root / case))
    for name in ("model.txt", "calibration.csv"):
        if expected[f"{POWER[0]}/{name}"] != expected[f"{POWER[1]}/{name}"]:
            raise ValueError(f"POWER cases must share {name}")
    return expected


def _snapshot(root: Path, case: str, name: str, expected: dict[str, str]) -> bytes:
    """Read one input once and require its verified digest."""
    data = (root / case / name).read_bytes()
    if _digest(data) != expected[f"{case}/{name}"]:
        raise ValueError(f"{case}/{name} changed after verification")
    return data


def registry_env(root: Path, scratch: Path, expected: dict[str, str]) -> dict[str, str]:
    """Build one pool-all rlib per distinct verified model from private snapshots.

    Include every paired evaluation in verification. Return Cargo environment
    overrides for a private GeneratedCase registry, caches and external crates.
    """
    root, scratch = root.resolve(), scratch.resolve()
    if root == scratch or root in scratch.parents:
        raise ValueError("scratch space must be outside the input directory")
    groups: dict[str, list[str]] = {}
    for case in CASE_DIRS:
        groups.setdefault(expected[f"{case}/model.txt"], []).append(case)

    tool = profile_static.find_llvm_profdata()
    deps = scratch / "deps"
    crates: dict[str, tuple[str, bytes]] = {}
    for digest, cases in groups.items():
        key = digest[:16]
        snapshot = scratch / "snapshots" / key
        snapshot.mkdir(parents=True)
        model = _snapshot(root, cases[0], "model.txt", expected)
        (snapshot / "model.txt").write_bytes(model)
        calibration = {_snapshot(root, case, "calibration.csv", expected) for case in cases}
        if len(calibration) != 1:
            raise ValueError(f"cases sharing a model need one calibration: {cases}")
        (snapshot / "calibration.csv").write_bytes(calibration.pop())
        # Verify the profiled build on every evaluation row bound to this model.
        rows = [_snapshot(root, case, "rows.csv", expected) for case in cases]
        (snapshot / "rows.csv").write_bytes(
            b"".join(r if r.endswith(b"\n") else r + b"\n" for r in rows))
        profile_static.build(snapshot, deps / f"libspinney_fixed-{key}.rlib", tool,
                             pool="all", metadata=key)
        crates[digest] = (key, model)

    entries = []
    for case in CASE_DIRS:
        key, model = crates[expected[f"{case}/model.txt"]]
        # The registry holds the snapshot bytes the crate was generated from.
        entries.append(
            f"    GeneratedCase {{\n"
            f"        case_dir: {bench_static.rust_str(str(root / case))},\n"
            f"        model: {bench_static.rust_bytes(model)},\n"
            f"        lleaves_cache: {bench_static.rust_str(str(scratch / 'lleaves' / case))},\n"
            f"        raw: spinney_fixed_{key}::predict_raw,\n    }},\n")
    registry = scratch / "registry.rs"
    registry.write_text(
        "// Generated by scripts/profile_hardware.py for one benchmark run. Do not edit.\n"
        f"const STATIC_SETTINGS: Option<&str> = Some({bench_static.rust_str(SETTINGS)});\n"
        "static STATIC_CASES: &[GeneratedCase] = &[\n" + "".join(entries) + "];\n")

    flags = [f for f in os.environ.get("CARGO_ENCODED_RUSTFLAGS", "").split("\x1f") if f]
    if "CARGO_ENCODED_RUSTFLAGS" not in os.environ:
        flags = os.environ.get("RUSTFLAGS", "").split()
    flags.append(f"-Ldependency={deps}")
    flags += [f"--extern=spinney_fixed_{key}={deps / f'libspinney_fixed-{key}.rlib'}"
              for key, _ in crates.values()]
    return {bench_static.REGISTRY_ENV: str(registry),
            "CARGO_ENCODED_RUSTFLAGS": "\x1f".join(flags)}


def summarize(markdown: str) -> hardware.Summary:
    """Validate a complete six-case report and divide Criterion medians by lleaves.

    Raise ValueError for ambiguous, missing or invalid results.
    """
    lines = markdown.splitlines()
    machine = hardware._header(lines, "Machine")
    run_id = hardware._header(lines, "Run ID")
    if lines.count("## Results") != 1:
        raise ValueError("expected exactly one results table")
    medians: dict[str, dict[str, float]] = {}
    shapes: dict[str, tuple[str, ...]] = {}
    for line in lines[lines.index("## Results") + 1:]:
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 10:
            raise ValueError(f"malformed results row: {line!r}")
        if cells[0] == "Dataset" or set(cells[0]) <= {"-", ":"}:
            continue
        dataset, engine = cells[0], cells[4]
        if dataset not in DATASETS or engine not in ENGINES:
            raise ValueError(f"unexpected results row: {line!r}")
        if shapes.setdefault(dataset, tuple(cells[1:4])) != tuple(cells[1:4]):
            raise ValueError(f"inconsistent model shape for {dataset}")
        engines = medians.setdefault(dataset, {})
        if engine in engines:
            raise ValueError(f"duplicate row for {dataset} {engine}")
        engines[engine] = hardware._positive(cells[8])
    for dataset in DATASETS:
        missing = set(ENGINES) - set(medians.get(dataset, {}))
        if missing:
            raise ValueError(f"{dataset} misses {sorted(missing)}")
    ratios = {dataset: {engine: value / engines[hardware.REFERENCE]
                        for engine, value in engines.items()}
              for dataset, engines in medians.items()}
    return hardware.Summary(machine=machine, run_id=run_id, ratios=ratios)


def benchmark(root: Path, machine: str, out: Path) -> None:
    """Verify inputs and run two short native cycles with a shared private registry.

    Save both raw reports and ratios.json keyed by run ID, dataset and engine.
    Check report provenance and input integrity before publishing ratios.
    """
    expected = verify(root)
    if root.resolve() in out.resolve().parents or root.resolve() == out.resolve():
        raise ValueError("output directory must be outside the input directory")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"output directory {out} must be empty")
    stamp = os.environ.get("GITHUB_RUN_ID") or time.strftime("%Y%m%d-%H%M%S")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    ratios = {}
    with tempfile.TemporaryDirectory(prefix="spinney-profile-") as scratch:
        registry = registry_env(root, Path(scratch), expected)
        for index in (1, 2):
            run_id = f"{machine}-{stamp}-{attempt}-{index}"
            env = {k: v for k, v in os.environ.items() if k != bench_static.REGISTRY_ENV}
            env.update(registry, OMP_NUM_THREADS="1", SPINNEY_LLEAVES_SMALL_MODEL="1",
                       SPINNEY_REPORT_SAMPLES=hardware.REPORT_SAMPLES,
                       SPINNEY_BENCH_DIR=str(root.resolve()), SPINNEY_MACHINE=machine,
                       SPINNEY_RUN_ID=run_id)
            subprocess.run(["cargo", "bench", "--bench", "baselines", "--",
                            *hardware.CRITERION_ARGS], env=env, check=True, cwd=hardware.REPO)
            # Move the report out so the input tree keeps its exact inventory.
            name = f"report-{run_id}.md"
            shutil.move(root / name, out / name)
            summary = summarize((out / name).read_text(encoding="utf-8"))
            if (summary.machine, summary.run_id) != (machine, run_id):
                raise ValueError(f"report provenance does not match {machine} {run_id}")
            ratios[run_id] = summary.ratios
    if verify(root) != expected:
        raise ValueError("inputs changed during benchmarking")
    (out / "ratios.json").write_text(json.dumps(ratios, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch generate, verify or benchmark and return the process status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "verify", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "generate":
            command.add_argument("--source-manifest", type=Path)
            command.add_argument("--offline", action="store_true")
            command.add_argument("--cache", type=Path, required=True,
                                 help="directory holding or receiving the UCI archive")
        if name == "benchmark":
            command.add_argument("--machine", required=True,
                                 help="neutral label recorded in reports")
            command.add_argument("--out", type=Path, required=True,
                                 help="empty directory for raw reports and ratios.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            metadata = generate(args.root, args.cache, offline=args.offline)
            if args.source_manifest:
                with args.source_manifest.open("x", encoding="utf-8") as dest:
                    dest.write(metadata)
        elif args.command == "verify":
            verify(args.root)
        else:
            benchmark(args.root, args.machine, args.out)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as err:
        print(f"profile_hardware: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
