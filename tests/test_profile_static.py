"""Offline contracts for fixed-model profiling. Only PGO needs a stand-in."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import profile_static as profile


TREE = """Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=0
decision_type=2
left_child=-1
right_child=-2
leaf_value=-1.5 2.25
is_linear=0
shrinkage=1


"""
MODEL = f"""tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=regression
feature_names=x y
feature_infos=[-10:10] [-10:10]
tree_sizes={len(TREE)}

{TREE}end of trees
"""
EVAL = [(0.0, 2.0), (3.0, 4.0)]
CAL = [(-1.0, 2.0), (3.0, 5.0)]
RUN = subprocess.run


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        offline = patch.dict(os.environ, CARGO_NET_OFFLINE="true")
        offline.start()
        self.addCleanup(offline.stop)
        root = Path(temp.name).resolve()
        self.case = root / "case with spaces"
        self.case.mkdir()
        (self.case / "model.txt").write_text(MODEL)
        self.rows = self.case / "rows.csv"
        self.cal = self.case / "calibration.csv"
        self.rows.write_text("0,2\n3,4\n")
        self.cal.write_text("-1,2\n3,5\n")
        self.output = root / "libspinney_fixed.rlib"
        self.tool = root / "custom-profdata"
        self.tool.touch(mode=0o755)

    def test_numeric_vectors_and_repeated_calibration(self):
        self.cal.write_text("-1e0,2\n3,5.0\n3,5\n")
        self.assertEqual(profile.read_inputs(self.case, 2), (EVAL, CAL + CAL[1:]))

    def test_reject_invalid_rows_in_either_file(self):
        for path in (self.rows, self.cal):
            original = path.read_text()
            for bad in ("", "\n", "1", "1,2,3", "1,", "x,2", "1,2\n,4",
                        "NaN,1", "1,-inf", "1e999,2"):
                with self.subTest(file=path.name, data=bad):
                    path.write_text(bad)
                    with self.assertRaises(ValueError):
                        profile.read_inputs(self.case, 2)
            path.write_text(original)

    def test_overlap_by_value_including_signed_zero(self):
        for duplicate in ("3,4", "3.0,4e0", "-0.0,2"):
            with self.subTest(duplicate=duplicate):
                self.cal.write_text("-1,2\n" + duplicate + "\n")
                with self.assertRaises(ValueError):
                    profile.read_inputs(self.case, 2)

    def test_consistently_wrong_width_cannot_train(self):
        self.rows.write_text("1\n")
        self.cal.write_text("2\n")
        with patch.object(profile, "score") as score:
            with self.assertRaises(ValueError):
                profile.build(self.case, self.output, self.tool)
            score.assert_not_called()
        self.assertFalse(self.output.exists())

    def exercise(self, corrupt=False):
        """Run real Rust builds with profile flags recorded instead of applied."""
        real_score = profile.score
        libraries = {}
        training = []
        checks = []
        raw = merged = None
        linked = False

        def run(args, **kwargs):
            nonlocal merged, linked
            cmd = list(map(str, args))
            self.assertFalse(kwargs.get("shell"))
            self.assertNotIn(self.case, Path(cmd[0]).resolve().parents)
            if cmd[0] == str(self.tool):
                self.assertEqual(cmd[1], "merge")
                self.assertIsNotNone(raw)
                self.assertTrue(str(raw) in cmd or str(raw.parent) in cmd)
                merged = Path(cmd[cmd.index("-o") + 1])
                merged.write_bytes(b"merged")
                return subprocess.CompletedProcess(cmd, 0)
            if Path(cmd[0]).name == "rustc":
                flags = [a for a in cmd if a.startswith("-Cprofile-")]
                if "--extern" in cmd:
                    if flags:
                        self.assertTrue(flags[0].startswith("-Cprofile-generate="))
                        linked = True
                elif "-o" in cmd:
                    for arg in ("--edition=2024", "-O", "-Ccodegen-units=1"):
                        self.assertIn(arg, cmd)
                    self.assertEqual(cmd[cmd.index("--crate-name") + 1], "spinney_fixed")
                    self.assertEqual(cmd[cmd.index("--crate-type") + 1], "rlib")
                    library = Path(cmd[cmd.index("-o") + 1])
                    self.assertNotEqual(library.resolve(), self.output)
                    libraries[library] = flags
                cmd = [a for a in cmd if a not in flags]
            return RUN(cmd, **kwargs)

        def score(library, rows, profile_dir=None):
            nonlocal raw
            if corrupt:
                self.assertEqual(self.output.read_bytes(), b"previous")
            else:
                self.assertFalse(self.output.exists())
            flags = libraries[library]
            bits = real_score(library, rows, profile_dir)
            if profile_dir is not None:
                self.assertEqual(flags, [f"-Cprofile-generate={profile_dir}"])
                self.assertTrue(linked)
                training.extend(rows)
                raw = profile_dir / "test.profraw"
                raw.write_bytes(b"profile")
            else:
                self.assertEqual(rows, EVAL)
                self.assertEqual(bits, [0xBFF8000000000000, 0x4002000000000000])
                checks.append(bool(flags))
                if flags:
                    self.assertIsNotNone(merged)
                    self.assertEqual(flags, [f"-Cprofile-use={merged}"])
                    if corrupt:
                        bits[-1] ^= 1
            return bits

        with patch("subprocess.run", run), patch.object(profile, "score", score):
            if corrupt:
                with self.assertRaises(ValueError):
                    profile.build(self.case, self.output, self.tool)
            else:
                args = ["--case", str(self.case), "--output", str(self.output),
                        "--llvm-profdata", str(self.tool)]
                self.assertEqual(profile.main(args), 0)
        self.assertEqual(training, CAL)
        self.assertCountEqual(checks, [False, True])

    def test_cli_builds_linkable_verified_library(self):
        self.exercise()
        main = self.output.with_name("consumer.rs")
        main.write_text("""fn main() {
    assert_eq!(spinney_fixed::predict_raw(&[0., 2.]), Some(-1.5));
    assert_eq!(spinney_fixed::predict(&[3., 4.]), Some(2.25));
    assert_eq!(spinney_fixed::predict(&[1.]), None);
}""")
        exe = main.with_suffix("")
        RUN(["rustc", "--edition=2024", main, "--extern",
             f"spinney_fixed={self.output}", "-o", exe], check=True)
        RUN([exe], check=True)

    def test_one_bit_error_on_last_row_preserves_previous_artifact(self):
        self.output.write_bytes(b"previous")
        self.exercise(corrupt=True)
        self.assertEqual(self.output.read_bytes(), b"previous")
