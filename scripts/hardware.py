"""Generate, verify and benchmark the shared hardware inputs.

Usage, from the repository root:
  python3 -B -m scripts.hardware generate target/hardware-inputs
  python3 -B -m scripts.hardware verify target/hardware-inputs
  python3 -B -m scripts.hardware benchmark target/hardware-inputs --machine my-host
  python3 -B -m scripts.hardware benchmark target/hardware-inputs --machine my-host --generated

See docs/hardware.md for pinned dependencies and the CI matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from scripts import bench_static
from scripts import generate_benchmarks as grid

REPO = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
CASE_DIRS = ("breast_cancer_wisconsin", "synthetic_t100_l31_f200", "diabetes", "digits")
DATASETS = ("breast_cancer_wisconsin", "synthetic", "diabetes", "digits")
CASE_FILES = ("model.txt", "rows.csv", "case.json")
INVENTORY = frozenset(f"{case}/{name}" for case in CASE_DIRS for name in CASE_FILES)
LLEAVES_CACHE = ".spinney-lleaves"
ENGINES = ("lightgbm_c_api", "bosk", "lleaves", "quickscorer_rs",
           "naive", "flat", "scorer", "ranked")
GENERATED = "generated"
REFERENCE = "lleaves"
SMALL_TREES = 64
SMALL_LEAVES = 15
MAX_HELD_OUT = 256
REPORT_SAMPLES = "1000"
CRITERION_ARGS = ("--warm-up-time", "0.03", "--measurement-time", "0.08",
                  "--sample-size", "15")
LINE = re.compile(r"([0-9a-f]{64})  (\S+)")


@dataclass
class Summary:
    """Criterion median divided by lleaves median, by dataset then engine."""

    machine: str
    run_id: str
    ratios: dict[str, dict[str, float]]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(root: Path, inventory: frozenset[str] = INVENTORY) -> None:
    """Write SHA256SUMS for the inventory (default: four cases) as hex, two spaces and path."""
    lines = [f"{_digest(root / relative)}  {relative}\n" for relative in sorted(inventory)]
    (root / MANIFEST).write_bytes("".join(lines).encode())


def _is_harness_output(relative: Path) -> bool:
    """Reports at the top level and lleaves caches inside a case are expected."""
    parts = relative.parts
    if len(parts) == 1:
        return parts[0] == MANIFEST or (parts[0].startswith("report-")
                                        and parts[0].endswith(".md"))
    return parts[0] in CASE_DIRS and parts[1] == LLEAVES_CACHE


def verify(root: Path, inventory: frozenset[str] = INVENTORY) -> dict[str, str]:
    """Raise ValueError for invalid inventory or hashes, excluding harness outputs.

    Returns the verified SHA-256 digests by relative path.
    """
    if root.is_symlink() or (root / MANIFEST).is_symlink():
        raise ValueError("input root and manifest must not be symlinks")
    try:
        text = (root / MANIFEST).read_bytes().decode()
    except (OSError, UnicodeDecodeError) as err:
        raise ValueError(f"cannot read {root / MANIFEST}: {err}") from err
    expected: dict[str, str] = {}
    for line in text.splitlines():
        match = LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"malformed manifest line: {line!r}")
        digest, relative = match.groups()
        if relative not in inventory or relative in expected:
            raise ValueError(f"unexpected or duplicate manifest entry: {relative}")
        expected[relative] = digest
    if set(expected) != inventory:
        raise ValueError(f"manifest misses {sorted(inventory - set(expected))}")

    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"input tree contains a symlink: {relative}")
        if path.is_file() and relative.as_posix() not in inventory \
                and not _is_harness_output(relative):
            raise ValueError(f"unexpected input file: {relative.as_posix()}")
    for relative, digest in expected.items():
        path = root / relative
        if not path.is_file():
            raise ValueError(f"missing input file: {relative}")
        if _digest(path) != digest:
            raise ValueError(f"hash mismatch: {relative}")
    return expected


def _require_clean_cache(root: Path, cases=CASE_DIRS) -> None:
    """Refuse lleaves caches that the harness would load without recompiling."""
    for case in cases:
        cache = root / case / LLEAVES_CACHE
        if cache.exists() or cache.is_symlink():
            raise ValueError(f"remove pre-existing native cache before benchmarking: {cache}")


def split_indices(size: int, seed: int) -> tuple[list[int], list[int]]:
    """Partition shuffled indices into training and at most 256 held-out rows."""
    if size < 2:
        raise ValueError("need at least two rows to hold one out")
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    held_out = min(MAX_HELD_OUT, max(1, size // 5))
    return sorted(indices[held_out:]), sorted(indices[:held_out])


def _small_case(root: Path, lgb, name: str, objective: str, x, y) -> None:
    """Train one small seeded model and write its held-out rows."""
    train, held_out = split_indices(len(x), grid.SEED)
    params = {
        "objective": objective,
        "num_leaves": SMALL_LEAVES,
        "max_depth": -1,
        "min_data_in_leaf": 5,
        "learning_rate": 0.1,
        "verbose": -1,
        "seed": grid.SEED,
        "deterministic": True,
        "num_threads": 1,
        "force_col_wise": True,
    }
    dataset = lgb.Dataset(x[train], label=y[train], free_raw_data=False)
    booster = lgb.train(params, dataset, num_boost_round=SMALL_TREES)
    grid._write_case(root / name, booster, x[held_out], dataset=name, objective=objective,
                     requested_leaves=SMALL_LEAVES, features=x.shape[1])


def generate(root: Path) -> None:
    """Reuse the grid generator helpers, add diabetes and digits parity, then hash."""
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"{root} must be empty or absent")
    lgb, np, datasets = grid._load_training_deps()
    root.mkdir(parents=True, exist_ok=True)

    spec = grid.ModelSpec(trees=100, leaves=31, features=200)
    x_train, y_train, x_eval = grid._make_synthetic_data(np, spec.features)
    grid._generate_synthetic_case(root, lgb, spec, x_train, y_train, x_eval)
    grid._generate_public_case(root, lgb, np, datasets)

    diabetes = datasets.load_diabetes()
    _small_case(root, lgb, "diabetes", "regression",
                np.asarray(diabetes.data, dtype=np.float64),
                np.asarray(diabetes.target, dtype=np.float64))
    digits = datasets.load_digits()
    _small_case(root, lgb, "digits", "binary",
                np.asarray(digits.data, dtype=np.float64),
                np.asarray(digits.target % 2, dtype=np.float64))
    write_manifest(root)
    verify(root)


def _header(lines: list[str], label: str) -> str:
    prefix = f"- {label}: `"
    values = [line[len(prefix):-1] for line in lines
              if line.startswith(prefix) and line.endswith("`")]
    if len(values) != 1 or not values[0]:
        raise ValueError(f"expected exactly one {label} line")
    return values[0]


def _positive(cell: str) -> float:
    try:
        value = float(cell)
    except ValueError:
        raise ValueError(f"invalid Criterion median {cell!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid Criterion median {cell!r}")
    return value


def summarize(markdown: str, *, generated: bool = False,
              datasets: tuple[str, ...] = DATASETS) -> Summary:
    """Require all baselines and, when requested, generated scores for every case."""
    expected = (*ENGINES, GENERATED) if generated else ENGINES
    lines = markdown.splitlines()
    machine = _header(lines, "Machine")
    run_id = _header(lines, "Run ID")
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
        if dataset not in datasets or engine not in expected:
            raise ValueError(f"unexpected results row: {line!r}")
        if shapes.setdefault(dataset, tuple(cells[1:4])) != tuple(cells[1:4]):
            raise ValueError(f"inconsistent model shape for {dataset}")
        engines = medians.setdefault(dataset, {})
        if engine in engines:
            raise ValueError(f"duplicate row for {dataset} {engine}")
        engines[engine] = _positive(cells[8])

    for dataset in datasets:
        missing = set(expected) - set(medians.get(dataset, {}))
        if missing:
            raise ValueError(f"{dataset} misses {sorted(missing)}")
    ratios = {dataset: {engine: value / engines[REFERENCE]
                        for engine, value in engines.items()}
              for dataset, engines in medians.items()}
    return Summary(machine=machine, run_id=run_id, ratios=ratios)


def _render(summary: Summary) -> str:
    lines = [
        f"### `{summary.machine}` run `{summary.run_id}`",
        "",
        "Criterion median divided by the lleaves Criterion median from the same "
        "host, case and run. Lower is faster. Do not compare across hosts.",
        "",
        "| Engine | " + " | ".join(DATASETS) + " |",
        "|---|" + "---:|" * len(DATASETS),
    ]
    for engine in (*ENGINES, GENERATED):
        if engine not in summary.ratios[DATASETS[0]]:
            continue
        cells = " | ".join(f"{summary.ratios[d][engine]:.3f}" for d in DATASETS)
        lines.append(f"| {engine} | {cells} |")
    return "\n".join(lines) + "\n\n"


def benchmark(root: Path, machine: str, *, generated: bool = False) -> None:
    """Verify inputs, run Cargo twice and publish separate summaries for this host.

    By default the runs share fresh lleaves caches next to the verified models.
    Generated trials share one temporary bench_static registry and private
    caches across both cycles, with input verification before and after.
    Each model snapshot is checked against the first verification's digest
    before the generator reads it.
    """
    expected = verify(root)
    _require_clean_cache(root)
    if not generated:
        _run_cycles(root, machine, {})
        return
    generator = bench_static.build_generator()
    with tempfile.TemporaryDirectory(prefix="spinney-hardware-") as scratch:
        registry = Path(scratch) / "registry.rs"
        models = {case: expected[f"{case}/model.txt"] for case in CASE_DIRS}
        bench_static.write_registry(root.resolve(), generator, registry, models=models)
        _run_cycles(root, machine, {bench_static.REGISTRY_ENV: str(registry)})


def _run_cycles(root: Path, machine: str, registry: dict[str, str]) -> None:
    """Run both Cargo cycles, recheck inputs and only then publish the summaries."""
    generated = bool(registry)
    rendered = []
    for index in (1, 2):
        run_id = f"{machine}-{run_stamp()}-{index}"
        text = run_pass(root, machine, run_id, registry)
        summary = summarize(text, generated=generated)
        if (summary.machine, summary.run_id) != (machine, run_id):
            raise ValueError(f"report provenance does not match {machine} {run_id}")
        rendered.append(_render(summary))
    verify(root)
    publish("".join(rendered))


def run_stamp() -> str:
    """Identify this workflow attempt, or the local start time outside CI."""
    stamp = os.environ.get("GITHUB_RUN_ID") or time.strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"


def run_pass(root: Path, machine: str, run_id: str, registry: dict[str, str]) -> str:
    """Run one native Cargo pass on the shared inputs and return its raw report."""
    env = {k: v for k, v in os.environ.items() if k != bench_static.REGISTRY_ENV}
    env.update(registry, OMP_NUM_THREADS="1", SPINNEY_LLEAVES_SMALL_MODEL="1",
               SPINNEY_REPORT_SAMPLES=REPORT_SAMPLES,
               SPINNEY_BENCH_DIR=str(root.absolute()), SPINNEY_MACHINE=machine,
               SPINNEY_RUN_ID=run_id)
    subprocess.run(["cargo", "bench", "--bench", "baselines", "--", *CRITERION_ARGS],
                   env=env, check=True, cwd=REPO)
    return (root / f"report-{run_id}.md").read_text(encoding="utf-8")


def publish(text: str) -> None:
    """Append to the GitHub job summary when set, otherwise print."""
    destination = os.environ.get("GITHUB_STEP_SUMMARY")
    if destination:
        with open(destination, "a", encoding="utf-8") as handle:
            handle.write(text)
    else:
        print(text, end="")


def main() -> None:
    """Dispatch generate, verify and benchmark commands for a local input directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "verify", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "benchmark":
            command.add_argument("--generated", action="store_true",
                                 help="include the generated Rust scorer")
            command.add_argument("--machine", required=True,
                                 help="neutral label recorded in reports")
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root)
    elif args.command == "verify":
        verify(args.root)
    else:
        try:
            benchmark(args.root, args.machine, generated=args.generated)
        except (bench_static.DriverError, OSError) as err:
            sys.exit(f"hardware: {err}")


if __name__ == "__main__":
    main()
