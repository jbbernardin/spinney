"""Offline contracts. Only tiny stand-in scorers and a registry probe use rustc."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import scripts
from scripts import bench_static, hardware, profile_hardware as driver, profile_static

POWER = ("power_plant_real", "power_plant_centered")
CASES = (*hardware.CASE_DIRS, *POWER)
DATASETS = (*hardware.DATASETS, *POWER)
ENGINES = (*hardware.ENGINES, "generated")
FILES = ("case.json", "model.txt", "rows.csv", "calibration.csv")


def write_case(root, name):
    index = CASES.index(name)
    case = root / name
    case.mkdir(parents=True)
    (case / "model.txt").write_bytes(f"model {min(index, 4)}\r\n".encode())
    (case / "rows.csv").write_text(f"{index},-0.0\n")
    (case / "calibration.csv").write_text("20,2\n")
    (case / "case.json").write_text(json.dumps(dict(
        dataset=DATASETS[index], features=2, rows=1, objective="regression",
        trees=10, leaves=5, requested_leaves=5)))


def seal(root):
    digests = {}
    for case in CASES:
        for name in FILES:
            relative = f"{case}/{name}"
            digests[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    (root / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in digests.items()))
    return digests


class Inputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "input cases"
        for name in CASES:
            write_case(self.root, name)
        self.expected = seal(self.root)

    def test_generation_filters_duplicate_features_and_replaces_manifest(self):
        root = self.base / "generated"

        def original(directory):
            for name in hardware.CASE_DIRS:
                write_case(directory, name)
                (directory / name / "calibration.csv").unlink()
            hardware.write_manifest(directory)

        def power(directory, cache):
            for name in POWER:
                write_case(directory, name)

        rows = {case: [(i, 0.0), (20, 2), (i, -0.0)]
                for i, case in enumerate(hardware.CASE_DIRS)}
        with patch.object(hardware, "generate", side_effect=original) as generate, \
                patch.object(driver, "training_rows", return_value=rows), \
                patch.object(driver, "generate_power", side_effect=power) as paired:
            driver.generate(root, self.base / "cache")
        generate.assert_called_once()
        paired.assert_called_once()
        verified = driver.verify(root)
        self.assertEqual(set(verified), set(self.expected))
        for path, digest in verified.items():
            self.assertEqual(digest, hashlib.sha256((root / path).read_bytes()).hexdigest())
            if not path.endswith("calibration.csv"):
                self.assertEqual(digest, self.expected[path])
        for name in CASES:
            self.assertEqual(profile_static.read_inputs(root / name, 2)[1], [(20, 2)])

    def test_power_stages_centered_rows_without_donor_or_sidecars(self):
        root = self.base / "power"
        root.mkdir()
        cache_dir = self.base / "cache"
        fit = [[i, 2, 3, 4, 5] for i in range(30)]
        centered_rows = [[7, 8, 9, 10, 11]]

        def synthesize(out, cache, offline, seed):
            self.assertEqual(cache, cache_dir)
            write_case(out / "cases", POWER[0])
            real = out / "cases" / POWER[0]
            (real / "case.json").write_text(json.dumps(dict(
                dataset=POWER[0], features=4, rows=1, objective="regression")))
            (real / "rows.csv").write_text("1,2,3,4\n")
            (real / "calibration.csv").write_text("2,3,4,5\n")
            (out / "cases" / "power_plant_synthetic").mkdir()
            (out / "fit.csv").write_text("".join(",".join(map(str, r)) + "\n" for r in fit))
            (out / "manifest.json").write_text('{"real_rows": 1}')

        def loadtxt(path, **kwargs):
            self.assertEqual(Path(path).name, "fit.csv")
            return fit

        def smooth(fit, count, seed, *, centered=False):
            self.assertTrue(centered)
            self.assertEqual(count, 1)
            return centered_rows

        def write(source, destination, rows, seed, centered):
            self.assertTrue(centered)
            self.assertEqual(rows, centered_rows)
            destination.mkdir(parents=True)
            for name in ("model.txt", "calibration.csv"):
                (destination / name).write_bytes((source / name).read_bytes())
            meta = json.loads((source / "case.json").read_text())
            meta["dataset"] = POWER[1]
            (destination / "case.json").write_text(json.dumps(meta))
            (destination / "rows.csv").write_text("7,8,9,10\n")
            (destination / "synthesis.json").write_text('{"centered": true}')

        # Stand in for the generation-only imports on hosts without NumPy or SciPy.
        synth = SimpleNamespace(generate=synthesize, SEED=42,
                                CASES=(POWER[0], "power_plant_synthetic"))
        smooth_power = SimpleNamespace(smooth=smooth, write_case=write)
        modules = {"scripts.synthesize_benchmarks": synth, "scripts.smooth_power": smooth_power,
                   "numpy": SimpleNamespace(loadtxt=loadtxt)}
        with patch.dict(sys.modules, modules), \
                patch.object(scripts, "smooth_power", smooth_power, create=True), \
                patch.object(scripts, "synthesize_benchmarks", synth, create=True):
            driver.generate_power(root, cache_dir)
        self.assertCountEqual([p.name for p in root.iterdir()], POWER)
        for name in POWER:
            self.assertCountEqual([p.name for p in (root / name).iterdir()], FILES)
        self.assertEqual((root / POWER[1] / "rows.csv").read_text(), "7,8,9,10\n")

    def test_exact_hashes_and_inventory(self):
        self.assertEqual(driver.verify(self.root), self.expected)
        for relative in self.expected:
            path = self.root / relative
            data = path.read_bytes()
            path.write_bytes(data + b" ")
            with self.assertRaises(ValueError, msg=relative):
                driver.verify(self.root)
            path.write_bytes(data)
        for extra in ("digits/build.rs", "power_plant_synthetic/model.txt",
                      "diabetes/.spinney-lleaves/lib.so", "report-old.md"):
            path = self.root / extra
            path.parent.mkdir(exist_ok=True)
            path.touch()
            with self.assertRaises(ValueError, msg=extra):
                driver.verify(self.root)
            path.unlink()
            if not any(path.parent.iterdir()):
                path.parent.rmdir()

    def test_manifest_cannot_redefine_inventory(self):
        manifest = self.root / "SHA256SUMS"
        lines = manifest.read_text().splitlines(True)
        for bad in (lines[1:], lines + lines[:1], lines + ["invalid\n"]):
            manifest.write_text("".join(bad))
            with self.assertRaises(ValueError):
                driver.verify(self.root)
        extra = self.root / "digits" / "score.rs"
        extra.write_bytes(b"")
        manifest.write_text("".join(lines) + hashlib.sha256(b"").hexdigest()
                            + "  digits/score.rs\n")
        with self.assertRaises(ValueError):
            driver.verify(self.root)

    def test_matching_hash_does_not_allow_symlink(self):
        path = self.root / "digits/model.txt"
        external = path.rename(self.base / "external")
        path.symlink_to(external)
        with self.assertRaises(ValueError):
            driver.verify(self.root)

    def test_rehashed_bad_splits_and_unpaired_power(self):
        for relative, data in (("digits/calibration.csv", "3.0,0\n"),
                               ("diabetes/calibration.csv", ""),
                               ("diabetes/calibration.csv", "1,nan\n"),
                               ("power_plant_centered/model.txt", "different"),
                               ("power_plant_centered/calibration.csv", "21,2\n"),
                               ("power_plant_centered/rows.csv", "20,2\n")):
            path = self.root / relative
            previous = path.read_bytes()
            path.write_text(data)
            seal(self.root)
            with self.assertRaises(ValueError, msg=relative):
                driver.verify(self.root)
            path.write_bytes(previous)

    def test_changed_snapshot_cannot_reach_builder(self):
        (self.root / "digits/model.txt").write_bytes(b"changed")
        scratch = self.base / "scratch"
        scratch.mkdir()

        def reject_changed(case, *args, **kwargs):
            self.assertNotEqual((case / "model.txt").read_bytes(), b"changed")

        with patch.object(profile_static, "find_llvm_profdata", return_value=self.base / "tool"), \
                patch.object(profile_static, "build", side_effect=reject_changed), \
                self.assertRaises(ValueError):
            driver.registry_env(self.root, scratch, self.expected)

    def test_link_and_call_all_six_registered_scorers(self):
        scratch = self.base / "private builds"
        scratch.mkdir()
        seen = {}
        tool = self.base / "llvm-profdata"
        tool.touch()

        def build(case, output, llvm_profdata, *, pool, metadata):
            self.assertEqual(pool, "all")
            self.assertEqual(llvm_profdata, tool)
            self.assertNotIn(self.root, case.resolve().parents)
            index = int((case / "model.txt").read_bytes().split()[1])
            self.assertNotIn(index, seen)
            evaluation, calibration = profile_static.read_inputs(case, 2)
            self.assertEqual(calibration, [(20, 2)])
            seen[index] = evaluation
            output.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rustc", *profile_static.LIBRARY_FLAGS, f"-Cmetadata={metadata}",
                            "-", "-o", output], check=True, text=True,
                           input=f"pub fn predict_raw(_: &[f64])->Option<f64>{{Some({index}.0)}}")

        with patch.object(profile_static, "find_llvm_profdata", return_value=tool), \
                patch.object(profile_static, "build", side_effect=build):
            env = driver.registry_env(self.root, scratch, self.expected)
        self.assertEqual(set(seen), set(range(5)))
        for i in range(6):
            self.assertIn((i, 0), seen[min(i, 4)])
        registry = Path(env[bench_static.REGISTRY_ENV]).resolve()
        self.assertIn(scratch, registry.parents)
        probe = """
struct GeneratedCase {
    case_dir: &'static str, model: &'static [u8], lleaves_cache: &'static str,
    raw: fn(&[f64]) -> Option<f64>,
}
include!(env!("SPINNEY_BENCH_STATIC_REGISTRY"));
fn main() {
    assert!(STATIC_SETTINGS.is_some());
    for c in STATIC_CASES {
        let path = std::path::Path::new(c.case_dir);
        assert_eq!(c.model, std::fs::read(path.join("model.txt")).unwrap());
        println!("{}\\t{}\\t{}", c.case_dir, c.lleaves_cache, (c.raw)(&[1.,2.]).unwrap());
    }
}
"""
        exe = scratch / "probe"
        flags = env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        subprocess.run(["rustc", "--edition=2024", *flags, "-", "-o", exe],
                       input=probe, text=True, check=True, env={**os.environ, **env})
        output = subprocess.check_output([exe], text=True)
        caches = set()
        scores = []
        for line in output.splitlines():
            directory, cache, score = line.split("\t")
            self.assertIn(scratch, Path(cache).resolve().parents)
            caches.add(cache)
            scores.append((directory, int(score)))
        self.assertEqual(len(caches), 6)
        self.assertCountEqual(scores, [(str(self.root / c), min(i, 4))
                                       for i, c in enumerate(CASES)])

    def test_metadata_reaches_all_three_compiles(self):
        tool = self.base / "llvm-profdata"
        tool.touch()
        phases = []

        def compile_library(source, output, *flags):
            phases.append(flags)
            output.parent.mkdir()
            output.touch()
            return output

        def score(library, rows, profile_dir=None):
            if profile_dir:
                (profile_dir / "data.profraw").touch()
            return [0] * len(rows)

        with patch.object(profile_static, "compile_library", side_effect=compile_library), \
                patch.object(profile_static, "score", side_effect=score), \
                patch.object(profile_static, "run") as run:
            run.return_value.stdout = "//! Features: 2. Trees: 10.\n"
            profile_static.build(self.root / "digits", self.base / "out.rlib",
                                 tool, pool="all", metadata="ab1234")
        self.assertEqual(len(phases), 3)
        for flags in phases:
            self.assertIn("-Cmetadata=ab1234", flags)

    def test_two_native_cycles_and_saved_ratios(self):
        out = self.base / "reports"
        reports = {}
        ratios = {}
        registry = {bench_static.REGISTRY_ENV: str(self.base / "registry.rs"),
                    "CARGO_ENCODED_RUSTFLAGS": "--cfg=probe"}

        def cargo(cmd, *, env, check, cwd):
            self.assertTrue(check)
            self.assertEqual(Path(cwd).resolve(), hardware.REPO)
            self.assertEqual(list(cmd), ["cargo", "bench", "--bench", "baselines",
                                         "--", *hardware.CRITERION_ARGS])
            for key, value in registry.items():
                self.assertEqual(env[key], value)
            self.assertEqual(env["SPINNEY_MACHINE"], "host")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertEqual(env["SPINNEY_LLEAVES_SMALL_MODEL"], "1")
            self.assertEqual(env["SPINNEY_REPORT_SAMPLES"], hardware.REPORT_SAMPLES)
            run = env["SPINNEY_RUN_ID"]
            self.assertNotIn(run, ratios)
            name = f"report-{run}.md"
            reports[name], ratios[run] = report(run, len(reports) + 1)
            (Path(env["SPINNEY_BENCH_DIR"]) / name).write_text(reports[name])
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(driver, "registry_env", return_value=registry) as prepare, \
                patch("subprocess.run", side_effect=cargo):
            driver.benchmark(self.root, "host", out)
        prepare.assert_called_once()
        self.assertEqual(len(reports), 2)
        for name, data in reports.items():
            self.assertEqual((out / name).read_text(), data)
        self.assertEqual(json.loads((out / "ratios.json").read_text()), ratios)

    def test_bad_provenance_prevents_publication(self):
        out = self.base / "reports"

        def cargo(cmd, *, env, **kwargs):
            path = Path(env["SPINNEY_BENCH_DIR"]) / f"report-{env['SPINNEY_RUN_ID']}.md"
            path.write_text(report("unrelated")[0])
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(driver, "registry_env", return_value={}), \
                patch("subprocess.run", side_effect=cargo), self.assertRaises(ValueError):
            driver.benchmark(self.root, "host", out)
        self.assertFalse((out / "ratios.json").exists())

    def test_reject_cache_before_any_build(self):
        cache = self.root / "digits/.spinney-lleaves"
        cache.mkdir()
        (cache / "model.so").touch()
        with patch.object(driver, "registry_env") as prepare, \
                patch("subprocess.run") as command, self.assertRaises(ValueError):
            driver.benchmark(self.root, "host", self.base / "out")
        prepare.assert_not_called()
        command.assert_not_called()


def report(run="one", cycle=1):
    lines = [f"- Run ID: `{run}`", "- Machine: `host`", "## Results",
             "| Dataset | Trees | Leaves | Features | Engine | Median | p99 | ns/tree "
             "| Criterion median | Error |"]
    expected = {}
    for i, name in enumerate(DATASETS, 1):
        reference = cycle * i
        expected[name] = {}
        for j, engine in enumerate(ENGINES, 1):
            median = reference if engine == "lleaves" else i + j
            lines.append(f"| {name} | 10 | 5/5 | 2 | {engine} | 70 | 100 | 7 | {median} | 0 |")
            expected[name][engine] = median / reference
    return "\n".join(lines) + "\n", expected


class Reports(unittest.TestCase):
    def test_same_pass_criterion_ratios(self):
        for cycle in (1, 2):
            text, ratios = report("trial", cycle)
            result = driver.summarize(text)
            self.assertEqual((result.machine, result.run_id), ("host", "trial"))
            self.assertEqual(result.ratios, ratios)

    def test_no_missing_baselines_or_generated_scores(self):
        text, _ = report()
        for row in text.splitlines(True)[4:]:
            with self.assertRaises(ValueError, msg=row):
                driver.summarize(text.replace(row, ""))

    def test_ambiguous_or_invalid_results(self):
        text, _ = report()
        last = text.splitlines()[-1]
        for bad in (text + last, text.replace(last, last.replace("5/5", "3/5")),
                    text.replace(POWER[1], "power_plant_synthetic"),
                    text.replace("lleaves", "unknown"), text + "- Machine: `other`"):
            with self.assertRaises(ValueError):
                driver.summarize(bad)
        for value in ("nan", "inf", "-1", "0", "bad"):
            cells = last.split("|")
            cells[-3] = value
            with self.assertRaises(ValueError):
                driver.summarize(text.replace(last, "|".join(cells)))
