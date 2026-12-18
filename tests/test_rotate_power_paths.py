"""Check standalone CSV and case paths on the host filesystem."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import rotate_power


class CasePathTests(unittest.TestCase):
    def test_case_directory_with_different_capitalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "real"
            source.mkdir()
            meta = dict(dataset="power_plant_real", features=4, objective="regression")
            (source / "case.json").write_text(json.dumps(meta))
            (source / "model.txt").write_bytes(b"model\n")
            (source / "calibration.csv").write_bytes(b"1,2,3,4\n")
            fit = np.random.default_rng(10).integers(0, 10000, (16, 5))
            np.savetxt(root / "fit.csv", fit, delimiter=",", fmt="%d")

            case = root / "rotated"
            alternate = root / "ROTATED"
            insensitive = (root / "REAL").exists()
            if not insensitive:
                alternate.mkdir()
            output = alternate / "rows.csv"
            result = subprocess.run(
                [sys.executable, rotate_power.__file__, "--fit", root / "fit.csv",
                 "--output", output, "--count", "8", "--seed", "42",
                 "--case-from", source, "--case-out", case],
                capture_output=True, text=True,
            )
            expected = rotate_power.rotate(fit, 8, 42)
            if insensitive:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("output", result.stderr)
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                np.testing.assert_array_equal(np.loadtxt(output, delimiter=","), expected)
            np.testing.assert_array_equal(
                np.loadtxt(case / "rows.csv", delimiter=","), expected[:, :4])
