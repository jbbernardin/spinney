"""Offline contracts for the compiled-engine matrix. No training or native runs."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import scripts
from scripts import bench_static, hardware, optimized

if __package__:
    from .test_hardware import CASES, ENGINES, report
else:
    from test_hardware import CASES, ENGINES, report


REAL = "power_plant_real"
CENTERED = "power_plant_centered"
SHAPES = {**CASES, REAL: (100, 31, 4), CENTERED: (100, 31, 4)}
FOLDERS = (*hardware.CASE_DIRS, REAL, CENTERED)


def write_case(folder, name):
    folder.mkdir(parents=True)
    power = name in (REAL, CENTERED)
    (folder / "model.txt").write_bytes(b"power" if power else name.encode())
    (folder / "rows.csv").write_bytes(b"1,2,3,4\r\n5,6,7,8\r\n")
    meta = dict(dataset="synthetic" if name.startswith("synthetic_") else name,
                rows=2, features=4, objective="regression")
    (folder / "case.json").write_text(json.dumps(meta))
    if power:
        (folder / "calibration.csv").write_bytes(b"0,1,2,3\n")
    if name == CENTERED:
        (folder / "synthesis.json").write_text('{"seed":42,"centered":true}')


def digests(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.glob("*/*") if p.is_file()}


def native_report(run="trial", scale=1):
    lines = report(run=run, scale=scale).splitlines()
    for i, (case, (trees, leaves, features)) in enumerate(SHAPES.items(), 1):
        engines = () if case in CASES else ENGINES
        for engine in (*engines, "generated"):
            median = i * scale if engine == "lleaves" else i * i / 10
            lines.append(f"| {case} | {trees} | {leaves}/{leaves} | {features} "
                         f"| {engine} | 100 | 150 | 1 | {median} | 0 |")
    return "\n".join(lines) + "\n"


class Reports(unittest.TestCase):
    def test_pair_criterion_medians_within_each_pass(self):
        for scale in (1, 4):
            result = optimized.summarize(native_report("pass", scale))
            self.assertEqual((result.machine, result.run_id), ("host-a", "pass"))
            self.assertEqual(set(result.ratios), set(SHAPES))
            for i, case in enumerate(SHAPES, 1):
                self.assertAlmostEqual(result.ratios[case]["generated"], i / (10 * scale))

    def test_each_measurement_is_required_exactly_once(self):
        text = native_report()
        rows = [line for line in text.splitlines(True)
                if line.startswith("| ") and line.split("|")[1].strip() in SHAPES]
        self.assertEqual(len(rows), 54)
        for row in rows:
            with self.assertRaises(ValueError, msg=row):
                optimized.summarize(text.replace(row, ""))
            with self.assertRaises(ValueError, msg=row):
                optimized.summarize(text + row)

    def test_reject_wrong_case_shape_or_criterion_value(self):
        text = native_report()
        row = text.splitlines()[-1]
        for field, value in [(1, "power_plant_synthetic"), (2, "99"),
                             (9, "nan"), (9, "inf"), (9, "0"), (9, "-1"), (9, "")]:
            cells = row.split("|")
            cells[field] = value
            with self.assertRaises(ValueError, msg=value):
                optimized.summarize(text.replace(row, "|".join(cells)))


class Workspace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "shared inputs"


class Generation(Workspace):
    def test_generate_once_from_fit_and_exclude_donor(self):
        cache = self.base / "cache"
        expected = {}

        def original(root):
            for name in hardware.CASE_DIRS:
                write_case(root / name, name)
            hardware.write_manifest(root)
            expected.update(digests(root))

        def synthesize(out, cache, offline, seed):
            self.assertEqual(cache, self.base / "cache")
            self.assertTrue(offline)
            write_case(out / "cases" / REAL, REAL)
            write_case(out / "cases" / "power_plant_synthetic", "power_plant_synthetic")
            (out / "fit.csv").write_text("1,2,3,4,5\n")
            (out / "manifest.json").write_text('{"real_rows":2,"seed":42}')

        def centered(source, destination, rows, seed, centered):
            self.assertEqual(source.name, REAL)
            self.assertIs(rows, smooth.smooth.return_value)
            self.assertTrue(centered)
            write_case(destination, CENTERED)

        synth = Mock(SEED=42)
        synth.generate.side_effect = synthesize
        smooth = Mock()
        smooth.write_case.side_effect = centered
        numpy = Mock()
        numpy.loadtxt.side_effect = lambda path, **kwargs: Path(path).read_bytes()
        modules = {"scripts.synthesize_benchmarks": synth, "scripts.smooth_power": smooth,
                   "numpy": numpy}
        with patch.dict(sys.modules, modules), patch.multiple(
                scripts, create=True, synthesize_benchmarks=synth, smooth_power=smooth), \
                patch.object(hardware, "generate", side_effect=original) as generate:
            optimized.generate(self.root, cache, offline=True)
        generate.assert_called_once()
        synth.generate.assert_called_once()
        smooth.smooth.assert_called_once()
        smooth.write_case.assert_called_once()
        args, kwargs = smooth.smooth.call_args
        self.assertTrue(kwargs["centered"])
        self.assertEqual(kwargs["count"] if "count" in kwargs else args[1], 2)
        fit = kwargs["fit"] if "fit" in kwargs else args[0]
        self.assertEqual(fit, b"1,2,3,4,5\n")
        self.assertEqual({p.name for p in self.root.iterdir()}, {*FOLDERS, "SHA256SUMS"})
        self.assertEqual(optimized.verify(self.root), digests(self.root))
        for path, digest in expected.items():
            self.assertEqual(digests(self.root)[path], digest)


class SharedInputs(Workspace):
    def setUp(self):
        super().setUp()
        for name in FOLDERS:
            write_case(self.root / name, name)
        self.manifest = self.root / "SHA256SUMS"
        self.hashes = digests(self.root)
        self.lines = [f"{digest}  {name}\n" for name, digest in self.hashes.items()]
        self.manifest.write_text("".join(self.lines))


class Inputs(SharedInputs):
    def test_exact_inventory_and_missing_or_duplicate_digest(self):
        self.assertEqual(optimized.verify(self.root), self.hashes)
        for line in self.lines:
            for bad in ("".join(self.lines).replace(line, ""), "".join(self.lines) + line):
                self.manifest.write_text(bad)
                with self.assertRaises(ValueError, msg=line):
                    optimized.verify(self.root)
        self.manifest.unlink()
        with self.assertRaises(ValueError):
            optimized.verify(self.root)

    def test_missing_or_modified_file(self):
        path = self.root / CENTERED / "rows.csv"
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            optimized.verify(self.root)
        path.unlink()
        with self.assertRaises(ValueError):
            optimized.verify(self.root)

    def test_links_even_with_identical_contents(self):
        for path in (self.root, self.manifest, self.root / REAL, self.root / REAL / "model.txt"):
            target = self.base / "saved"
            path.rename(target)
            path.symlink_to(target)
            with self.assertRaises(ValueError, msg=str(path)):
                optimized.verify(self.root)
            path.unlink()
            target.rename(path)

    def test_extra_case_even_if_manifest_lists_it(self):
        write_case(self.root / "power_plant_synthetic", "power_plant_synthetic")
        self.manifest.write_text("".join(f"{v}  {k}\n" for k, v in digests(self.root).items()))
        with self.assertRaises(ValueError):
            optimized.verify(self.root)


class Trials(SharedInputs):
    def setUp(self):
        super().setUp()
        self.summary = self.base / "summary.md"
        self.runs = {}
        self.models = defaultdict(list)
        self.failure = None
        env = {bench_static.REGISTRY_ENV: "untrusted.rs", "GITHUB_STEP_SUMMARY": str(self.summary)}
        self.start(patch.dict(os.environ, env))
        self.commands = self.start(patch("subprocess.run", side_effect=self.command))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def command(self, args, **kwargs):
        if args[:2] == ["cargo", "build"]:
            self.assertNotIn(bench_static.REGISTRY_ENV, kwargs["env"])
            name = args[args.index("--example") + 1]
            artifact = dict(reason="compiler-artifact", target=dict(name=name),
                            executable=str(self.base / name))
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps(artifact))
        if Path(args[0]).parent == self.base:
            snapshot = Path(args[-1]).resolve()
            self.assertNotIn(self.root, snapshot.parents)
            variant = (Path(args[0]).name, *args[1:-1])
            self.models[variant].append(snapshot.read_bytes())
            return subprocess.CompletedProcess(args, 0, stdout="")

        self.assertEqual(args, ["cargo", "bench", "--bench", "baselines", "--",
                                *hardware.CRITERION_ARGS])
        env = kwargs["env"]
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["SPINNEY_LLEAVES_SMALL_MODEL"], "1")
        self.assertEqual(env["SPINNEY_MACHINE"], "host-a")
        self.assertEqual(Path(env["SPINNEY_BENCH_DIR"]).resolve(), self.root)
        registry = Path(env[bench_static.REGISTRY_ENV]).resolve()
        self.assertTrue(registry.is_file())
        self.assertNotIn(self.root, registry.parents)
        run = env["SPINNEY_RUN_ID"]
        self.assertNotIn(run, self.runs)
        self.runs[run] = registry
        raw = native_report(run, len(self.runs))
        if len(self.runs) == 6:
            if self.failure == "missing":
                return subprocess.CompletedProcess(args, 0)
            if self.failure == "wrong run":
                raw = native_report("other")
            if self.failure == "wrong host":
                raw = raw.replace("host-a", "host-b")
            if self.failure == "incomplete":
                raw = raw.rsplit("\n", 2)[0]
            if self.failure in ("tamper", "rehash"):
                (self.root / REAL / "rows.csv").write_bytes(b"changed")
                if self.failure == "rehash":
                    self.manifest.write_text("".join(
                        f"{v}  {k}\n" for k, v in digests(self.root).items()))
        (self.root / f"report-{run}.md").write_text(raw)
        return subprocess.CompletedProcess(args, 0)

    def test_cli_runs_each_variant_twice_with_private_registries(self):
        argv = ["optimized", "benchmark", str(self.root), "--machine", "host-a"]
        with patch.object(sys, "argv", argv):
            optimized.main()
        self.assertEqual(set(self.models), {("static_trees",), ("static_trees", "--pool", "all"),
                                           ("mask_trees",)})
        for snapshots in self.models.values():
            self.assertCountEqual(snapshots, [(self.root / c / "model.txt").read_bytes()
                                              for c in FOLDERS])
        registries = list(self.runs.values())
        self.assertEqual(len(registries), 6)
        self.assertEqual(len({r.parent for r in registries}), 3)
        for registry in set(registries):
            self.assertEqual(registries.count(registry), 2)
            self.assertFalse(registry.parent.exists())
        output = self.summary.read_text()
        for run in self.runs:
            self.assertTrue((self.root / f"report-{run}.md").is_file())
            self.assertIn(run, output)
        for case in SHAPES:
            self.assertIn(case, output)
        self.assertIn("lleaves", output)
        self.assertIn("0.10", output)
        for ratio in ("0.60", "0.30", "0.20", "0.15", "0.12"):
            self.assertIn(ratio, output)
        self.assertEqual(optimized.verify(self.root), self.hashes)

    def test_missing_model_digest_stops_before_build(self):
        self.manifest.write_text("".join(line for line in self.lines
                                         if f"{CENTERED}/model.txt" not in line))
        with self.assertRaises(ValueError):
            optimized.benchmark(self.root, "host-a")
        self.commands.assert_not_called()

    def test_untrusted_files_stop_before_build(self):
        for name in ("registry.rs", "digits/generated.rs", f"{REAL}/.spinney-lleaves/lib.so"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"untrusted")
            with self.assertRaises(ValueError, msg=name):
                optimized.benchmark(self.root, "host-a")
            self.commands.assert_not_called()
            path.unlink()

    def test_model_swap_before_generation(self):
        with patch.object(bench_static, "build_generator") as build:
            def swap(**kwargs):
                (self.root / "diabetes/model.txt").write_bytes(b"swapped")
                return self.base / "static_trees"

            build.side_effect = swap
            with self.assertRaises((ValueError, bench_static.DriverError)):
                optimized.benchmark(self.root, "host-a")
        build.assert_called()
        for snapshots in self.models.values():
            self.assertNotIn(b"swapped", snapshots)

    def check_failure(self, failure):
        self.failure = failure
        with self.assertRaises((ValueError, FileNotFoundError, bench_static.DriverError)):
            optimized.benchmark(self.root, "host-a")
        self.assertEqual(len(self.runs), 6)
        for run in list(self.runs)[:5]:
            self.assertTrue((self.root / f"report-{run}.md").is_file())
        self.assertFalse(self.summary.exists() and self.summary.read_text())

    def test_missing_report(self):
        self.check_failure("missing")

    def test_wrong_run(self):
        self.check_failure("wrong run")

    def test_wrong_machine(self):
        self.check_failure("wrong host")

    def test_incomplete_last_pass(self):
        self.check_failure("incomplete")

    def test_recheck_inputs_after_last_pass(self):
        self.check_failure("tamper")

    def test_replacing_manifest_cannot_hide_changed_inputs(self):
        self.check_failure("rehash")
