"""Offline contracts for the hardware benchmark driver."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import hardware


CASES = {
    "breast_cancer_wisconsin": (100, 31, 30),
    "synthetic": (100, 31, 200),
    "diabetes": (64, 15, 10),
    "digits": (64, 15, 64),
}
ENGINES = ("lightgbm_c_api", "bosk", "lleaves", "quickscorer_rs",
           "naive", "flat", "scorer", "ranked")


class Inputs(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "inputs"
        self.root.mkdir()
        self.manifest = self.root / "SHA256SUMS"
        self.lines = []
        for case in CASES:
            folder = "synthetic_t100_l31_f200" if case == "synthetic" else case
            (self.root / folder).mkdir()
            for name in ("model.txt", "rows.csv", "case.json"):
                relative = f"{folder}/{name}"
                data = relative.encode() + b"\r\n"
                (self.root / relative).write_bytes(data)
                self.lines.append(f"{hashlib.sha256(data).hexdigest()}  {relative}\n")
        self.manifest.write_text("".join(self.lines))

    def test_portable_inventory_and_cache(self):
        self.manifest.unlink()
        hardware.write_manifest(self.root)
        self.assertCountEqual(self.manifest.read_text().splitlines(True), self.lines)
        hardware.verify(self.root)
        cache = self.root / "digits" / ".spinney-lleaves"
        cache.mkdir()
        (cache / "lleaves-abc.so").write_bytes(b"compiled")
        (self.root / "report-first.md").touch()
        hardware.verify(self.root)

    def test_changed_missing_or_extra_input(self):
        for name in ("model.txt", "case.json", "rows.csv"):
            path = self.root / "diabetes" / name
            original = path.read_bytes()
            path.write_bytes(original.replace(b"\r", b" "))
            with self.assertRaises(ValueError):
                hardware.verify(self.root)
            path.unlink()
            with self.assertRaises(ValueError):
                hardware.verify(self.root)
            path.write_bytes(original)
        (self.root / "unexpected").mkdir()
        (self.root / "unexpected/model.txt").touch()
        with self.assertRaises(ValueError):
            hardware.verify(self.root)

    def test_bad_inventory(self):
        valid = "".join(self.lines)
        for bad in ("", valid[1:], valid + self.lines[0], "".join(self.lines[1:]),
                    valid.replace("digits/", "../digits/"), valid + "garbage\n"):
            self.manifest.write_text(bad)
            with self.assertRaises(ValueError):
                hardware.verify(self.root)
        for path in (self.root / "digits").iterdir():
            path.unlink()
        self.manifest.write_text("".join(self.lines[:-3]))
        with self.assertRaises(ValueError):
            hardware.verify(self.root)

    def test_invalid_inputs_stop_before_cargo(self):
        (self.root / "digits/model.txt").write_bytes(b"changed")
        with patch("subprocess.run") as cargo:
            with self.assertRaises(ValueError):
                hardware.benchmark(self.root, "host-a")
            cargo.assert_not_called()

    def test_two_complete_runs(self):
        summary = self.root.parent / "summary.md"
        reports = {}

        def cargo(args, *, env, check, **kwargs):
            self.assertTrue(check)
            self.assertEqual(args[:4], ["cargo", "bench", "--bench", "baselines"])
            options = args[args.index("--") + 1:]
            self.assertEqual(len(options), 6)
            self.assertEqual(dict(zip(options[::2], options[1::2])), {
                "--warm-up-time": "0.03", "--measurement-time": "0.08",
                "--sample-size": "15",
            })
            self.assertEqual(env["OMP_NUM_THREADS"], "1")
            self.assertGreaterEqual(int(env.get("SPINNEY_REPORT_SAMPLES", "1000")), 1000)
            self.assertEqual(Path(env["SPINNEY_BENCH_DIR"]), self.root)
            self.assertEqual(env["SPINNEY_MACHINE"], "host-a")
            run = env["SPINNEY_RUN_ID"]
            self.assertNotIn(run, reports)
            reports[run] = report(run=run, scale=len(reports) + 1)
            (self.root / f"report-{run}.md").write_text(reports[run])

        with patch.dict(os.environ, GITHUB_STEP_SUMMARY=str(summary)):
            with patch("subprocess.run", side_effect=cargo):
                hardware.benchmark(self.root, "host-a")
        self.assertEqual(len(reports), 2)
        output = summary.read_text()
        for run, raw in reports.items():
            self.assertEqual((self.root / f"report-{run}.md").read_text(), raw)
            self.assertIn(run, output)
        for label in ("host-a", "criterion", *CASES, *ENGINES):
            self.assertIn(label, output.lower())


def report(machine="host-a", run="first", scale=1):
    """Build artificial harness output with distinct per-case reference values."""
    lines = [
        f"- Run ID: `{run}`",
        f"- Machine: `{machine}`",
        "", "## Results", "",
        "| Dataset | Trees | Leaves (req/act) | Features | Baseline | Median (ns) "
        "| p99 (ns) | ns / tree | Criterion median (ns) | Max diff vs LightGBM |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for i, (case, (trees, leaves, features)) in enumerate(CASES.items(), 1):
        for j, engine in enumerate(ENGINES, 1):
            value = i * scale if engine == "lleaves" else j
            lines.append(f"| {case} | {trees} | {leaves}/{leaves} | {features} "
                         f"| {engine} | 100.0 | 150.0 | 1.000 | {value}.0 | 0.00e0 |")
    return "\n".join(lines) + "\n"


class Reports(unittest.TestCase):
    def test_ratios_are_local_to_case_machine_and_run(self):
        for host, run, scale in (("a", "one", 1), ("a", "two", 2), ("b", "one", 4)):
            result = hardware.summarize(report(host, run, scale))
            self.assertEqual((result.machine, result.run_id), (host, run))
            self.assertEqual(set(result.ratios), set(CASES))
            for i, case in enumerate(CASES, 1):
                expected = {engine: 1.0 if engine == "lleaves" else j / (i * scale)
                            for j, engine in enumerate(ENGINES, 1)}
                self.assertEqual(result.ratios[case], expected)

    def test_missing_duplicate_or_mixed_rows(self):
        text = report()
        rows = text.splitlines(True)
        for row in rows[-len(ENGINES):]:
            with self.assertRaises(ValueError):
                hardware.summarize(text.replace(row, ""))
        for bad in ("", "".join(rows[:-8]), text + rows[-1], "".join(rows[1:]),
                    text + report("host-b"), text + report(run="second"),
                    text.replace("synthetic | 100 | 31/31 | 200", "synthetic | 100 | 31/31 | 30", 1)):
            with self.assertRaises(ValueError):
                hardware.summarize(bad)

    def test_invalid_criterion_cells(self):
        for engine in ("lleaves", "ranked"):
            row = next(line for line in report().splitlines() if f"| {engine} |" in line)
            for value in ("n/a", "", "nan", "inf", "0", "-1"):
                cells = row.split("|")
                cells[-3] = f" {value} "
                with self.assertRaises(ValueError):
                    hardware.summarize(report().replace(row, "|".join(cells)))


class Holdouts(unittest.TestCase):
    def test_seeded_disjoint_partition(self):
        for size in (442, 1797):
            train, evaluation = hardware.split_indices(size, 42)
            self.assertTrue(train)
            self.assertTrue(0 < len(evaluation) <= 256)
            self.assertCountEqual(train + evaluation, range(size))
            self.assertEqual((train, evaluation), hardware.split_indices(size, 42))
            self.assertNotEqual(set(evaluation), set(hardware.split_indices(size, 43)[1]))
