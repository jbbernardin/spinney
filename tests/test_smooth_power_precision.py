"""Regression tests for hundredths precision and CLI write failures."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import smooth_power


class PrecisionTests(unittest.TestCase):
    def test_rejects_values_finer_than_hundredths(self):
        # Rounding these would collapse both features and push AT below 1.004.
        fit = np.array([[1.004, 40.001, 990, 50, 400], [1.004, 40.002, 990, 50, 480]])
        with self.assertRaisesRegex(ValueError, "decimals"):
            smooth_power.smooth(fit, 2, 0)

    def test_accepts_hundredths_parsed_from_text(self):
        fit = np.loadtxt(["0.29,40.07,1013.25,99.99,480.48", "0.31,40.08,1013.26,99.98,480.47"],
                         delimiter=",")
        rows = smooth_power.smooth(fit, 2, 3)
        self.assertTrue((rows >= fit.min(axis=0)).all())
        self.assertTrue((rows <= fit.max(axis=0)).all())


class CliWriteTests(unittest.TestCase):
    def test_missing_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            fit = Path(directory) / "fit.csv"
            fit.write_text("1.00,40,990,50,400\n1.03,40,990,50,480\n")
            output = Path(directory) / "missing" / "output.csv"
            result = subprocess.run(
                [sys.executable, smooth_power.__file__, "--fit", fit,
                 "--output", output, "--seed", "5", "--count", "2"],
                capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("smooth_power:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
