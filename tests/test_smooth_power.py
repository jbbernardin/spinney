"""Offline behavioral tests using only invented numerical rows."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts import smooth_power


def toy_fit():
    # Unequal column scales make raw and standardized distances disagree.
    values = np.random.default_rng(10).integers(0, 100, (18, 5))
    return values / [10, 100, 1, 5, 2]


class SmoothTests(unittest.TestCase):
    def test_seeded_single_draw(self):
        # default_rng(seed).choice without replacement, then 12 normal
        # weights in increasing distance order. No distance ties or retries.
        # Seed 2 selects row 15 with neighbors 2,11,17,12,8,10,3,7,1,9,14,4.
        # Seed 42 selects row 1 and clips AP below and RH above the range.
        for seed, expected in [
            (2, [3.63, 0.02, 60.49, 12.43, 44.89]),
            (42, [7.51, 0.51, 6.00, 18.20, 16.62]),
        ]:
            with self.subTest(seed=seed):
                rows = smooth_power.smooth(toy_fit(), 1, seed)
                np.testing.assert_array_equal(rows, [expected])

    def test_reproducible_new_features_and_precision(self):
        fit = toy_fit()
        original = fit.copy()
        rows = smooth_power.smooth(fit, count=14, seed=71)
        np.testing.assert_array_equal(fit, original)
        np.testing.assert_array_equal(rows, smooth_power.smooth(fit, 14, 71))
        self.assertFalse(np.array_equal(rows, smooth_power.smooth(fit, 14, 72)))
        self.assertIsInstance(rows, np.ndarray)
        self.assertEqual(rows.shape, (14, 5))
        self.assertTrue(np.isfinite(rows).all())
        self.assertTrue((rows >= fit.min(axis=0)).all())
        self.assertTrue((rows <= fit.max(axis=0)).all())
        np.testing.assert_array_equal(rows, np.round(rows, 2))
        features = set(map(tuple, rows[:, :4]))
        self.assertEqual(len(features), 14)
        self.assertTrue(features.isdisjoint(map(tuple, fit[:, :4])))

    def test_distinct_anchors_and_locality(self):
        # Each group has exactly 12 other neighbors per row. V identifies
        # the anchor. A local perturbation leaves the group's PE unchanged.
        fit = np.array([
            [base + i, base + i / 10, 1000, 50, power]
            for base, power in [(0, 480), (100, 420)]
            for i in range(13)
        ])
        rows = smooth_power.smooth(fit, len(fit), 123)
        ordered = rows[rows[:, 1].argsort()]
        np.testing.assert_array_equal(ordered[:, [1, 4]], fit[:, [1, 4]])
        np.testing.assert_array_equal(ordered[:, 2:4], fit[:, 2:4])
        self.assertTrue((np.abs(ordered[:, 0] - fit[:, 0]) < 40).all())

    def test_two_rows_retry_collisions_after_rounding(self):
        # Only two unused feature tuples exist, regardless of generated PE.
        fit = np.array([[1, 40, 990, 50, 400], [1.03, 40, 990, 50, 480]])
        rows = smooth_power.smooth(fit, 2, 5)
        np.testing.assert_array_equal(
            rows[rows[:, 0].argsort(), :4],
            [[1.01, 40, 990, 50], [1.02, 40, 990, 50]],
        )

    def test_impossible_even_with_different_targets(self):
        fit = np.array([[1, 40, 990, 50, 400], [1, 41, 990, 50, 480]])
        # NotImplementedError subclasses RuntimeError. Require a diagnostic.
        with self.assertRaisesRegex((ValueError, RuntimeError), r"\S"):
            smooth_power.smooth(fit, 1, 9)

    def test_invalid_inputs(self):
        fit = toy_fit()
        repeated = fit.copy()
        repeated[-1, :4] = fit[0, :4]
        for invalid in [fit[0], fit[:, :4], fit.T, fit[:0], fit[:1], repeated]:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                smooth_power.smooth(invalid, 1, 0)
        for col, value in [(0, np.nan), (2, -np.inf), (4, np.inf)]:
            invalid = fit.copy()
            invalid[0, col] = value
            with self.subTest(col=col), self.assertRaises(ValueError):
                smooth_power.smooth(invalid, 1, 0)
        for count in [-1, 0, 1.5, len(fit) + 1]:
            with self.subTest(count=count), self.assertRaises((TypeError, ValueError)):
                smooth_power.smooth(fit, count, 0)


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fit = Path(directory.name) / "fit.csv"
        self.output = self.fit.with_name("output.csv")
        np.savetxt(self.fit, toy_fit(), delimiter=",", fmt="%.2f")

    def invoke(self, count):
        return subprocess.run(
            [sys.executable, smooth_power.__file__, "--fit", self.fit,
             "--output", self.output, "--seed", "27", "--count", str(count)],
            cwd=self.fit.parent, capture_output=True, text=True,
        )

    def test_headerless_csv_matches_api(self):
        result = self.invoke(7)
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.output.open(newline="") as stream:
            rows = np.array(list(csv.reader(stream)), dtype=float)
        np.testing.assert_array_equal(rows, smooth_power.smooth(toy_fit(), 7, 27))

    def test_clean_failure(self):
        for count in [19, 1]:
            if count == 1:
                self.fit.write_text("1,2,3,4,5\n1,3,3,4,6\n")
            with self.subTest(count=count):
                result = self.invoke(count)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(self.output.exists() and self.output.stat().st_size)
