"""Offline contracts for generated hardware trials. No native commands run."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import bench_static, hardware

if __package__:
    from .test_hardware import CASES, ENGINES, report
else:
    from test_hardware import CASES, ENGINES, report


def generated_report(run="first", scale=1):
    """Add generated measurements with distinct ratios in each case and cycle."""
    rows = report(run=run, scale=scale).splitlines()
    for i, (case, (trees, leaves, features)) in enumerate(CASES.items(), 1):
        rows.append(f"| {case} | {trees} | {leaves}/{leaves} | {features} "
                    f"| generated | 100 | 150 | 1 | {i * i} | 0 |")
    return "\n".join(rows) + "\n"


class GeneratedReports(unittest.TestCase):
    def test_local_ratios_include_all_engines(self):
        for scale in (1, 2):
            result = hardware.summarize(generated_report(scale=scale), generated=True)
            expected = hardware.summarize(report(scale=scale)).ratios
            for i, case in enumerate(CASES, 1):
                expected[case]["generated"] = i / scale
            self.assertEqual(result.ratios, expected)

    def test_every_engine_required_for_every_case(self):
        text = generated_report()
        for row in text.splitlines(keepends=True):
            if any(f"| {engine} |" in row for engine in (*ENGINES, "generated")):
                with self.assertRaises(ValueError, msg=row):
                    hardware.summarize(text.replace(row, ""), generated=True)

    def test_duplicate_mismatched_or_invalid_generated_row(self):
        text = generated_report()
        row = text.splitlines()[-1]
        for bad in (text + row, text.replace(row, row.replace("15/15", "14/14")),
                    text.replace("generated", "unknown")):
            with self.assertRaises(ValueError):
                hardware.summarize(bad, generated=True)
        for value in ("", "n/a", "nan", "inf", "0", "-1"):
            cells = row.split("|")
            cells[-3] = value
            with self.assertRaises(ValueError, msg=value):
                hardware.summarize(text.replace(row, "|".join(cells)), generated=True)


class GeneratedTrials(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.root = base / "verified inputs"
        for relative in hardware.INVENTORY:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(relative.encode() + b"\r\n")
        hardware.write_manifest(self.root)
        self.summary = base / "summary.md"
        self.generator = base / "static_trees"
        self.models = []
        self.registries = []
        self.runs = []
        self.make_report = generated_report
        self.cargo = self.start(patch("subprocess.run", side_effect=self.run_command))
        self.build = self.start(patch.object(bench_static, "build_generator",
                                             wraps=bench_static.build_generator))
        self.write = self.start(patch.object(bench_static, "write_registry",
                                             wraps=bench_static.write_registry))
        self.start(patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(self.summary)))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def run_command(self, args, **kwargs):
        """Exercise the real registry writer with simulated Cargo and generator output."""
        if args[:2] == ["cargo", "build"]:
            self.assertNotIn(bench_static.REGISTRY_ENV, kwargs["env"])
            artifact = {"reason": "compiler-artifact", "target": {"name": "static_trees"},
                        "executable": str(self.generator)}
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(artifact))
        if Path(args[0]) == self.generator:
            snapshot = Path(args[-1])
            self.assertNotIn(self.root, snapshot.resolve().parents)
            self.models.append(snapshot.read_bytes())
            return subprocess.CompletedProcess(args, 0, stdout="")

        self.assertEqual(args, ["cargo", "bench", "--bench", "baselines", "--",
                                *hardware.CRITERION_ARGS])
        env = kwargs["env"]
        self.assertEqual(Path(env["SPINNEY_BENCH_DIR"]).resolve(), self.root)
        self.assertEqual(env["SPINNEY_MACHINE"], "host-a")
        self.assertEqual(env["SPINNEY_LLEAVES_SMALL_MODEL"], "1")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        if self.make_report is report:
            self.assertNotIn(bench_static.REGISTRY_ENV, env)
        else:
            registry = Path(env[bench_static.REGISTRY_ENV])
            self.assertTrue(registry.is_file())
            self.assertNotIn(self.root, registry.resolve().parents)
            self.registries.append(registry)
            self.assertCountEqual(self.models, [(self.root / case / "model.txt").read_bytes()
                                                for case in hardware.CASE_DIRS])
        run = env["SPINNEY_RUN_ID"]
        self.assertNotIn(run, self.runs)
        self.runs.append(run)
        raw = self.make_report(run=run, scale=len(self.runs))
        (self.root / f"report-{run}.md").write_text(raw)
        return subprocess.CompletedProcess(args, 0)

    def invoke(self, *options):
        argv = ["hardware", "benchmark", str(self.root), "--machine", "host-a", *options]
        with patch.object(sys, "argv", argv):
            hardware.main()

    def test_default_remains_baselines_only(self):
        self.make_report = report
        with patch.dict(os.environ):
            os.environ.pop(bench_static.REGISTRY_ENV, None)
            self.invoke()
        self.assertEqual(len(self.runs), 2)
        self.build.assert_not_called()
        self.write.assert_not_called()
        self.assertNotIn("| generated |", self.summary.read_text())

    def test_cli_shares_one_private_registry_and_reports_both_cycles(self):
        with patch.dict(os.environ, {bench_static.REGISTRY_ENV: "untrusted.rs"}):
            self.invoke("--generated")
        self.build.assert_called_once()
        self.write.assert_called_once()
        self.assertEqual(len(self.runs), 2)
        self.assertEqual(self.registries[0], self.registries[1])
        self.assertFalse(self.registries[0].parent.exists())
        hardware.verify(self.root)
        output = self.summary.read_text()
        for run in self.runs:
            self.assertIn(run, output)
        for engine in ENGINES:
            self.assertEqual(output.count(f"| {engine} |"), 2)
        rows = [line.split("|")[2:-1] for line in output.splitlines()
                if line.startswith("| generated |")]
        self.assertEqual([[float(cell) for cell in row] for row in rows],
                         [[1, 2, 3, 4], [0.5, 1, 1.5, 2]])

    def test_unverified_inputs_and_existing_cache_stop_before_build(self):
        model = self.root / "digits/model.txt"
        original = model.read_bytes()
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            hardware.benchmark(self.root, "host-a", generated=True)
        model.write_bytes(original)
        (model.parent / hardware.LLEAVES_CACHE).mkdir()
        with self.assertRaisesRegex(ValueError, "cache"):
            hardware.benchmark(self.root, "host-a", generated=True)
        self.build.assert_not_called()
        self.write.assert_not_called()
        self.cargo.assert_not_called()

    def test_missing_generated_in_second_cycle_aborts_publication(self):
        def incomplete(run, scale):
            return (generated_report if scale == 1 else report)(run=run, scale=scale)

        self.make_report = incomplete
        with self.assertRaises(ValueError):
            self.invoke("--generated")
        self.assertEqual(len(self.runs), 2)
        self.assertFalse(self.registries[0].parent.exists())
        self.assertFalse(self.summary.exists() and self.summary.read_text())

    def test_recheck_digests_before_publication(self):
        def changed(run, scale):
            if scale == 2:
                (self.root / "diabetes/rows.csv").write_bytes(b"changed")
            return generated_report(run, scale)

        self.make_report = changed
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.invoke("--generated")
        self.assertEqual(len(self.runs), 2)
        self.assertFalse(self.summary.exists() and self.summary.read_text())
