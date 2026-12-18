"""Exercise the profiling command up to the offline generator boundary."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import profile_static


class PoolProfileTests(unittest.TestCase):
    def test_generator_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            tool = root / "tool"
            tool.touch()
            case = root / "case"
            for mode in (None, "all", "thresholds", "leaves"):
                args = ["--case", str(case), "--output", str(root / "out"),
                        "--llvm-profdata", str(tool)]
                options = [] if mode is None else ["--pool", mode]
                with self.subTest(mode=mode), patch.object(profile_static, "run") as run:
                    run.side_effect = InterruptedError("stop before training")
                    with patch("sys.stderr"):
                        self.assertEqual(profile_static.main(args + options), 1)
                    cmd = run.call_args.args[0]
                    self.assertEqual(cmd[cmd.index("--") + 1:], [*options, case / "model.txt"])
