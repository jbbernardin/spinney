import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.smooth_power import smooth, write_case


class CenteredTests(unittest.TestCase):
    def test_seeded_centered_rows_and_case(self):
        fit = np.random.default_rng(5).integers(0, 1000, size=(100, 5)) / 100
        rows = smooth(fit, 50, 6, centered=True)
        np.testing.assert_array_equal(rows, smooth(fit, 50, 6, centered=True))
        self.assertFalse(np.array_equal(rows, smooth(fit, 50, 6)))
        self.assertEqual(len(np.unique(np.vstack((fit, rows))[:, :4], axis=0)), 150)
        self.assertTrue(np.isin(rows[:, 1], fit[:, 1]).all())
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            meta = dict(dataset="power_plant_real", features=4, objective="regression")
            (case / "case.json").write_text(json.dumps(meta))
            (case / "model.txt").write_bytes(b"model")
            (case / "calibration.csv").write_bytes(b"calibration")
            out = case / "result"
            write_case(case, out, rows, 6, True)
            self.assertEqual((out / "model.txt").read_bytes(), b"model")
            self.assertEqual((out / "calibration.csv").read_bytes(), b"calibration")
            self.assertEqual(json.loads((out / "case.json").read_text())["rows"], len(rows))
            np.testing.assert_array_equal(np.loadtxt(out / "rows.csv", delimiter=","), rows[:, :4])
            with self.assertRaises(FileExistsError):
                write_case(case, out, rows, 6, True)
