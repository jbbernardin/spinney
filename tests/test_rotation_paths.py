import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ExportCollision(unittest.TestCase):
    def test_reject_case_files_and_hard_links_before_generation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fit = root / "fit.csv"
            fit.write_text("unreadable,fit\n")
            source = root / "real"
            source.mkdir()
            model = source / "model.txt"
            model.write_text("protected")
            alias = root / "alias"
            alias.hardlink_to(model)
            destination = root / "rotated"
            for output in (model, alias, destination / "rows.csv"):
                with self.subTest(output=output):
                    result = subprocess.run(
                        [sys.executable, "-B", "-m", "scripts.rotate_power",
                         "--fit", fit, "--count", "1", "--seed", "3",
                         "--case-from", source, "--case-out", destination,
                         "--output", output], text=True, capture_output=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("output", result.stderr)
                    self.assertFalse(destination.exists())
                    self.assertEqual(model.read_text(), "protected")
