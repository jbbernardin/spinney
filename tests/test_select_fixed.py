"""Offline selector contracts. Timing samples are always injected."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import profile_static as profile
from scripts import select_fixed as fixed


TRAIN = [(-1., 0., 0., 0.), (2., 0., 0., 0.)]
SELECT = [(3., 0., 0., 0.), (4., 0., 0., 0.), (5., 0., 0., 0.)]
EVAL = [(0., 0., 0., 0.), (6., 0., 0., 0.)]
NAME = "libspinney_fixed.rlib"
MODEL = (profile.ROOT / "tests/fixtures/binary_basic/model.txt").read_bytes()


class ChoiceTests(unittest.TestCase):
    def test_median_and_tie_ignore_insertion_order(self):
        samples = {"pool": [1, 99, 2], "plain": [2, 2, 2], "mask": [1, 3, 3]}
        for order in (samples, dict(reversed(list(samples.items())))):
            self.assertEqual(fixed.choose(order), "plain")


class SelectTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.dict(os.environ, CARGO_NET_OFFLINE="true"))
        self.case = root / "case with spaces"
        self.case.mkdir()
        self.out = root / "result"
        self.tool = root / "llvm-profdata"
        self.tool.touch(mode=0o755)
        self.model = self.case / "model.txt"
        self.model.write_bytes(MODEL)
        self.cal = self.case / "calibration.csv"
        self.cal.write_text("-1,0,0,0\n2,0,0,0\n3,0,0,0\n4,0,0,0\n5,0,0,0\n")
        (self.case / "rows.csv").write_text("0,0,0,0\n6,0,0,0\n")
        (self.case / "spinney_fixed.rs").write_text("invalid Rust")
        self.samples = {"plain": [4, 4, 4], "pool": [2, 100, 2],
                        "mask": [1, 3, 3], "pgo": [2, 1, 1]}
        self.picked = None
        self.checked = []
        self.measured = {}
        self.bad = None

        def choose(timings):
            self.assertEqual(timings, self.measured)
            self.picked = original(timings)
            return self.picked

        original = fixed.choose
        stack.enter_context(patch.object(fixed, "choose", choose))
        stack.enter_context(patch.object(fixed, "measure", self.measure))
        self.build = stack.enter_context(patch.object(profile, "build", side_effect=self.pgo))
        self.inputs = stack.enter_context(patch.object(profile, "read_inputs",
                                                       wraps=profile.read_inputs))

    def pgo(self, case, output, llvm_profdata, *, pool=None):
        self.assertEqual((llvm_profdata.resolve(), pool), (self.tool, "all"))
        self.assertNotEqual(case.resolve(), self.case)
        self.assertEqual((case / "model.txt").read_bytes(), MODEL)
        check, train = profile.read_inputs(case, 4)
        self.assertEqual(train, TRAIN)
        self.assertTrue(set(check) <= set(SELECT))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"pgo")

    def measure(self, engine, library, rows, rounds):
        self.assertEqual(rows, SELECT)
        self.assertNotIn(engine, self.measured)
        self.assertEqual(library.read_bytes(), engine.encode())
        self.assertIn((engine, SELECT), self.checked)
        self.assertIn(("plain", SELECT), self.checked)
        values = self.samples[engine]
        self.assertEqual(rounds, len(values))
        self.measured[engine] = values.copy()
        return values.copy()

    def score(self, library, rows):
        engine = library.read_bytes().decode()
        if rows == EVAL:
            self.assertIsNotNone(self.picked)
            self.assertIn(engine, ("plain", self.picked))
        else:
            self.assertEqual(rows, SELECT)
        self.checked.append((engine, rows))
        bits = [0] * len(rows)
        if self.bad == (engine, rows):
            bits[-1] = 1 << 63  # -0.0 instead of +0.0
        return bits

    def fake_tools(self, mask_error=None):
        """Give each generator a distinct artifact and simulate a changing case."""
        def run(cmd, **kwargs):
            args = list(map(str, cmd))
            self.assertEqual(Path(kwargs["cwd"]).resolve(), profile.ROOT)
            if args[0] == "rustc":
                return subprocess.CompletedProcess(args, 0, "rustc 1.85.0 (test)\n")
            self.assertEqual(args[0], "cargo")
            self.assertIn("--offline", args)
            example = args[args.index("--example") + 1]
            options = args[args.index("--") + 1:]
            model = Path(options.pop()).resolve()
            self.assertNotIn(self.case, model.parents)
            self.assertEqual(model.read_bytes(), MODEL)
            self.model.write_bytes(b"changed")
            if example == "mask_trees" and mask_error:
                raise RuntimeError(mask_error)
            engine = {("static_trees", ()): "plain",
                      ("static_trees", ("--pool", "all")): "pool",
                      ("mask_trees", ()): "mask"}[example, tuple(options)]
            return subprocess.CompletedProcess(args, 0, f"//! Features: 4. Trees: 1.\n{engine}")

        def compile_library(source, output, *flags):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(source.read_bytes().splitlines()[-1])
            return output

        for name, fake in [("run", run), ("compile_library", compile_library),
                           ("score", self.score)]:
            replacement = patch.object(profile, name, fake)
            replacement.start()
            self.addCleanup(replacement.stop)

    def decision(self):
        return json.loads((self.out / "decision.json").read_text())

    def test_prospective_selection_and_snapshot(self):
        self.fake_tools()
        fixed.select(self.case, self.out, 3, self.tool)
        self.build.assert_called_once()
        decision = self.decision()
        self.assertEqual(decision["selected"], "pgo")
        self.assertEqual(decision["timings_ns"], self.samples)
        self.assertEqual(decision["model_sha256"], hashlib.sha256(MODEL).hexdigest())
        self.assertIn("1.85.0", decision["rustc"])
        self.assertIn("--edition=2024", decision["flags"])
        self.assertIn("-O", decision["flags"])
        self.assertEqual((self.out / NAME).read_bytes(), b"pgo")
        self.assertCountEqual([e for e, rows in self.checked if rows == EVAL],
                              ["plain", "pgo"])

    def test_cli_single_round_with_pgo(self):
        self.fake_tools()
        self.samples = {name: values[:1] for name, values in self.samples.items()}
        self.assertEqual(fixed.main(["--case", str(self.case), "--out", str(self.out),
                                     "--rounds", "1", "--llvm-profdata", str(self.tool)]), 0)
        self.build.assert_called_once()
        self.assertEqual(self.decision()["timings_ns"], self.samples)
        self.assertEqual((self.out / NAME).read_bytes(), b"mask")

    def test_cli_default_rounds_real_libraries(self):
        def measure(engine, library, rows, rounds):
            self.assertEqual((rows, rounds), (SELECT, 7))
            self.measured[engine] = [1 if engine == "mask" else 2] * rounds
            return self.measured[engine]

        with patch.object(fixed, "measure", measure):
            self.assertEqual(fixed.main(["--case", str(self.case), "--out", str(self.out)]), 0)
        self.build.assert_not_called()
        self.assertTrue(self.inputs.called)
        self.assertEqual(set(self.measured), {"plain", "pool", "mask"})
        self.assertEqual(self.decision()["selected"], "mask")
        self.assertEqual(len(profile.score(self.out / NAME, EVAL)), len(EVAL))

    def test_mask_limits_reported(self):
        for reason in ("tree 0 has 33 leaves, but mask_trees supports at most 32",
                       "model needs more than 1048576 mask and leaf entries; "
                       "use fewer trees or distinct thresholds"):
            with self.subTest(reason=reason):
                self.model.write_bytes(MODEL)
                self.measured.clear()
                self.picked = None
                self.fake_tools(f'cargo failed: Error: "{reason}"')
                self.out = self.out.with_name(self.out.name + "x")
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    fixed.select(self.case, self.out, 3)
                self.assertIn("mask", errors.getvalue().lower())
                self.assertEqual(set(self.measured), {"plain", "pool"})
                self.assertEqual(self.decision()["selected"], "pool")
                self.assertEqual((self.out / NAME).read_bytes(), b"pool")

    def test_unexpected_mask_failure_aborts(self):
        self.fake_tools("cargo failed: unexpected compiler failure")
        try:
            fixed.select(self.case, self.out, 3)
        except NotImplementedError:
            raise
        except RuntimeError as error:
            self.assertIn("unexpected compiler failure", str(error))
        else:
            self.fail("unexpected mask failure was ignored")
        self.assertFalse((self.out / NAME).exists())

    def reject(self, rounds=3, tool=None):
        with self.assertRaises(ValueError):
            fixed.select(self.case, self.out, rounds, tool)
        self.assertFalse((self.out / NAME).exists())
        self.assertFalse((self.out / "decision.json").exists())

    def test_even_a_losing_candidate_must_match_last_selector_bit(self):
        self.fake_tools()
        self.bad = ("mask", SELECT)
        self.reject()
        self.assertIn(self.bad, self.checked)
        self.assertIsNone(self.picked)

    def test_held_out_mismatch_aborts_without_reselection(self):
        self.fake_tools()
        self.bad = ("pool", EVAL)
        self.reject()
        self.assertEqual(self.picked, "pool")
        self.assertIn(self.bad, self.checked)

    def test_invalid_splits_never_train_or_measure(self):
        self.fake_tools()
        for data in ("", "1,2,3,4", "1,2,3,4\n-0,0e0,0,0", "1,2,3,4\nNaN,2,3,4",
                     "1,2,3,4\n1.0,2,3,4", "1,2\n3,4"):
            with self.subTest(data=data):
                self.model.write_bytes(MODEL)
                self.cal.write_text(data)
                self.reject(tool=self.tool)
        self.build.assert_not_called()
        self.assertFalse(self.measured)

    def test_invalid_rounds(self):
        self.fake_tools()
        for rounds in (-1, 0, 2):
            with self.subTest(rounds=rounds):
                self.model.write_bytes(MODEL)
                self.reject(rounds)
        self.assertFalse(self.measured)

    def test_existing_output_preserved(self):
        self.out.mkdir()
        library = self.out / NAME
        library.write_bytes(b"keep")
        with self.assertRaises((ValueError, FileExistsError)):
            fixed.select(self.case, self.out, 3)
        self.assertEqual(library.read_bytes(), b"keep")

    def test_case_tool_via_symlink_rejected_before_build(self):
        tool = self.case / "llvm-profdata"
        tool.touch(mode=0o755)
        alias = self.tool.with_name("alias")
        alias.symlink_to(tool)
        self.reject(tool=alias)
        self.build.assert_not_called()
