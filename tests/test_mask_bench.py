"""Verify driver selection without executing benchmark workloads."""
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import bench_static as bench


class MaskBenchmarkTests(unittest.TestCase):
    def test_generator_selection_and_conflicting_flags(self):
        with tempfile.TemporaryDirectory() as root:
            case = Path(root) / "case"
            case.mkdir()
            (case / "case.json").write_text("{}")
            args = ["--bench-dir", root, "--mask"]
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                bench.parse_args([*args, "--block-trees", "4"])
            options, criterion = bench.parse_args([*args, "--", "--quick"])
            self.assertEqual(criterion, ["--", "--quick"])
            messages = "\n".join(json.dumps({
                "reason": "compiler-artifact", "target": {"name": name},
                "executable": str(Path(root) / name),
            }) for name in ("static_trees", "mask_trees"))
            with patch.object(bench.subprocess, "run") as cargo:
                cargo.return_value = subprocess.CompletedProcess([], 0, messages)
                generator = bench.build_generator(mask=options.mask)
                cmd = cargo.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--example") + 1], "mask_trees")
                self.assertEqual(generator, Path(root) / "mask_trees")
