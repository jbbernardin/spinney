"""Generate, verify and benchmark the six compiled-engine hardware cases.

Usage, from the repository root:
  python3 -B -m scripts.optimized generate target/optimized-inputs --cache target/uci-cache
  python3 -B -m scripts.optimized verify target/optimized-inputs
  python3 -B -m scripts.optimized benchmark target/optimized-inputs --machine my-host

The inputs are the four hardware.py cases plus the UCI power plant real and
centered cases. Each host runs two native passes per compiled variant and
reports Criterion medians divided by the lleaves median of the same pass.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from scripts import bench_static, hardware

REAL = "power_plant_real"
CENTERED = "power_plant_centered"
CASE_DIRS = (*hardware.CASE_DIRS, REAL, CENTERED)
DATASETS = (*hardware.DATASETS, REAL, CENTERED)
REAL_FILES = (*hardware.CASE_FILES, "calibration.csv")
INVENTORY = hardware.INVENTORY | {f"{REAL}/{name}" for name in REAL_FILES} | {
    f"{CENTERED}/{name}" for name in (*REAL_FILES, "synthesis.json")}
# Label, mask_trees instead of static_trees, and the static_trees --pool mode.
VARIANTS = (("static_trees", False, None), ("pool_all", False, "all"),
            ("mask_trees", True, None))
TARGET = 0.10


def generate(root: Path, cache: Path, *, offline: bool = False) -> str:
    """Keep hardware.generate's four cases and add the two paired POWER cases.

    Use synthesize_benchmarks.generate with the verified UCI cache, then
    smooth the fit table with centered=True and write_case for the same
    evaluation count. Keep calibration and synthesis metadata, omit the
    donor and intermediate tables, and write a complete SHA256SUMS.
    """
    import numpy as np
    from scripts import smooth_power, synthesize_benchmarks as synth

    hardware.generate(root)
    seed = synth.SEED
    with tempfile.TemporaryDirectory(prefix="spinney-power-") as scratch:
        out = Path(scratch) / "power"
        synth.generate(out, cache, offline, seed)
        metadata = (out / "manifest.json").read_text(encoding="utf-8")
        count = json.loads(metadata)["real_rows"]
        fit = np.loadtxt(out / "fit.csv", delimiter=",", ndmin=2)
        rows = smooth_power.smooth(fit, count, seed, centered=True)
        (root / REAL).mkdir()
        for name in REAL_FILES:
            shutil.copyfile(out / "cases" / REAL / name, root / REAL / name)
        smooth_power.write_case(root / REAL, root / CENTERED, rows, seed, centered=True)
    hardware.write_manifest(root, INVENTORY)
    verify(root)
    return metadata


def verify(root: Path) -> dict[str, str]:
    """Return SHA-256 by relative path or raise ValueError for invalid inputs.

    Require the exact six-case inventory, regular files and unique hashes
    per path. Reject links, generated code and caches. Allow raw harness
    reports at the root after a run.
    """
    expected = hardware.verify(root, INVENTORY)
    # hardware.verify tolerates lleaves caches in the original cases. Here
    # every variant uses private caches, so any cache in the inputs is foreign.
    hardware._require_clean_cache(root, CASE_DIRS)
    return expected


def summarize(markdown: str) -> hardware.Summary:
    """Validate one full native report and divide Criterion medians by lleaves.

    Require all eight baselines and generated for every dataset. Raise
    ValueError for missing, duplicate, inconsistent or invalid measurements.
    """
    return hardware.summarize(markdown, generated=True, datasets=DATASETS)


def _render(variant: str, summaries: list[hardware.Summary]) -> str:
    runs = ", ".join(f"`{s.run_id}`" for s in summaries)
    lines = [
        f"### `{summaries[0].machine}` {variant}, runs {runs}",
        "",
        "Generated Criterion median divided by the lleaves Criterion median from "
        f"the same host, case and pass. Lower is faster. Target: {TARGET:.2f} or below.",
        "",
        "| Dataset | " + " | ".join(f"pass {i}" for i in range(1, len(summaries) + 1))
        + f" | Both <= {TARGET:.2f} |",
        "|---|" + "---:|" * len(summaries) + "---|",
    ]
    for dataset in DATASETS:
        ratios = [s.ratios[dataset][hardware.GENERATED] for s in summaries]
        met = "yes" if all(r <= TARGET for r in ratios) else "no"
        lines.append(f"| {dataset} | " + " | ".join(f"{r:.3f}" for r in ratios) + f" | {met} |")
    return "\n".join(lines) + "\n\n"


def benchmark(root: Path, machine: str) -> None:
    """Run two native passes per private default, pool-all and mask registry.

    Bind model snapshots to verified digests. Require fresh matching reports
    and unchanged inputs before publishing paired ratios and the 0.10 target
    to GITHUB_STEP_SUMMARY or stdout. Preserve raw reports on failure.
    """
    expected = verify(root)
    try:
        rendered = _measure(root, machine, expected)
    finally:
        if verify(root) != expected:
            raise ValueError("input digests changed during the benchmark")
    hardware.publish("".join(rendered))


def _measure(root: Path, machine: str, expected: dict[str, str]) -> list[str]:
    models = {case: expected[f"{case}/model.txt"] for case in CASE_DIRS}
    stamp = hardware.run_stamp()
    rendered = []
    for variant, mask, pool in VARIANTS:
        generator = bench_static.build_generator(mask=mask)
        with tempfile.TemporaryDirectory(prefix="spinney-optimized-") as scratch:
            registry = Path(scratch) / "registry.rs"
            bench_static.write_registry(root.resolve(), generator, registry,
                                        models=models, pool=pool)
            summaries = []
            for index in (1, 2):
                run_id = f"{machine}-{stamp}-{variant}-{index}"
                if (root / f"report-{run_id}.md").exists():
                    raise ValueError(f"stale report for run {run_id}")
                text = hardware.run_pass(root, machine, run_id,
                                         {bench_static.REGISTRY_ENV: str(registry)})
                summary = summarize(text)
                if (summary.machine, summary.run_id) != (machine, run_id):
                    raise ValueError(f"report provenance does not match {machine} {run_id}")
                summaries.append(summary)
        rendered.append(_render(variant, summaries))
    return rendered



def main() -> None:
    """Dispatch generate ROOT --cache DIR [--offline], verify ROOT or benchmark ROOT --machine HOST."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "verify", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "generate":
            command.add_argument("--cache", type=Path, required=True,
                                 help="directory holding the pinned UCI archive")
            command.add_argument("--source-manifest", type=Path)
            command.add_argument("--offline", action="store_true",
                                 help="fail instead of downloading on a cache miss")
        if name == "benchmark":
            command.add_argument("--machine", required=True,
                                 help="neutral label recorded in reports")
    args = parser.parse_args()
    try:
        if args.command == "generate":
            metadata = generate(args.root, args.cache, offline=args.offline)
            if args.source_manifest:
                with args.source_manifest.open("x", encoding="utf-8") as dest:
                    dest.write(metadata)
        elif args.command == "verify":
            verify(args.root)
        else:
            benchmark(args.root, args.machine)
    except (bench_static.DriverError, OSError, ValueError) as err:
        sys.exit(f"optimized: {err}")


if __name__ == "__main__":
    main()
