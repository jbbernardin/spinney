"""Offline rotation contracts using invented rows only."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import rotate_power as power


def toy_fit(n=32):
    values = np.random.default_rng(10).integers(0, 10000, (n, 5))
    return values / [10, 100, 1, 5, 2]


class RotationTests(unittest.TestCase):
    def test_greedy_groups_follow_unused_neighbors_within_query_limit(self):
        # Independent exhaustive distance ranks on a small, tie-free sample.
        for n in (27, 256):
            with self.subTest(n=n):
                fit = toy_fit(n)
                groups = power._groups(fit, np.random.default_rng(71))
                scaled = fit / fit.std(axis=0) * [1, 5, 1, 1, 1]
                unused = set(range(n))
                index = 0
                for anchor in np.random.default_rng(71).permutation(n):
                    if anchor not in unused:
                        continue
                    distances = np.linalg.norm(scaled - scaled[anchor], axis=1)
                    nearest = set(distances.argsort()[:96]) & unused
                    if len(nearest) < 8:
                        continue
                    expected = sorted(nearest, key=distances.__getitem__)[:8]
                    group = groups[index]
                    self.assertEqual(group[0], anchor)
                    self.assertCountEqual(group, expected)
                    unused.difference_update(group)
                    index += 1
                self.assertEqual(len(groups), index)
                if n > 96:
                    self.assertGreaterEqual(len(unused), 8)

    def test_haar_draws_are_orthogonal_and_unbiased(self):
        rng = np.random.default_rng(13)
        draws = np.stack([power._haar(rng) for _ in range(1024)])
        self.assertEqual(draws.shape, (1024, 7, 7))
        np.testing.assert_array_equal(draws[0], power._haar(np.random.default_rng(13)))
        products = draws @ draws.transpose(0, 2, 1)
        np.testing.assert_allclose(products, np.broadcast_to(np.eye(7), products.shape),
                                   rtol=0, atol=1e-12)
        # Uncorrected QR biases diagonal signs. Haar entries have mean
        # zero and second moment 1/7, with both determinant signs possible.
        np.testing.assert_allclose(draws.mean(axis=0), 0, atol=0.06)
        np.testing.assert_allclose((draws ** 2).mean(axis=0), 1 / 7, atol=0.035)
        self.assertLess(abs(np.linalg.det(draws).mean()), 0.15)

    def test_unrounded_rotation_preserves_means_and_cross_covariances(self):
        fit = toy_fit(8)
        rows = power._rotate_group(fit.copy(), np.random.default_rng(19))
        self.assertEqual(rows.shape, fit.shape)
        np.testing.assert_allclose(rows.mean(axis=0), fit.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(np.cov(rows.T), np.cov(fit.T), rtol=1e-12)
        self.assertFalse(np.isin(rows[:, 1], fit[:, 1]).any())
        self.assertFalse(np.array_equal(rows, rows.round(2)))
        other = power._rotate_group(fit.copy(), np.random.default_rng(20))
        self.assertFalse(np.array_equal(rows, other))

    def test_reflection_in_centered_space(self):
        # For R = -I the result is independent of the chosen QR basis.
        fit = toy_fit(8)
        expected = 2 * fit.mean(axis=0) - fit
        with patch.object(power, "_haar", return_value=-np.eye(7)):
            rows = power._rotate_group(fit, np.random.default_rng(11))
        np.testing.assert_allclose(rows, expected, rtol=1e-12, atol=1e-11)

    def test_seeded_sample_and_precision(self):
        fit = toy_fit()
        original = fit.copy()
        rows = power.rotate(fit, count=19, seed=42)
        np.testing.assert_array_equal(fit, original)
        np.testing.assert_array_equal(rows, power.rotate(fit, np.int64(19), 42))
        self.assertFalse(np.array_equal(rows, power.rotate(fit, 19, 43)))
        self.assertEqual(rows.shape, (19, 5))
        self.assertTrue(np.isfinite(rows).all())
        self.assertTrue((rows >= fit.min(axis=0)).all())
        self.assertTrue((rows <= fit.max(axis=0)).all())
        np.testing.assert_array_equal(rows, rows.round(2))
        self.assertTrue(np.isin(rows[:, 1], fit[:, 1]).all())
        features = set(map(tuple, rows[:, :4]))
        self.assertEqual(len(features), len(rows))
        self.assertTrue(features.isdisjoint(map(tuple, fit[:, :4])))

    def test_local_v_levels_and_constant_columns(self):
        fit = toy_fit(16)
        fit[:, 2] = 1000
        fit[:8, 1] = np.arange(8)
        fit[8:, 1] = np.arange(100, 108)
        fit[:8, 4] = 400
        fit[8:, 4] = 480
        rows = power.rotate(fit, 16, 9)
        np.testing.assert_array_equal(rows[rows[:, 1].argsort(), 1:3], fit[:, 1:3])
        np.testing.assert_array_equal(rows[:, 4], np.where(rows[:, 1] < 8, 400, 480))

    def test_clip_round_filter_and_sample_after_rotation(self):
        # Control the raw draws to force one fit collision and one repeat
        # after rounding, despite different PE. Only six rows survive.
        fit = np.array([[i, 40, 990, 50, 400 + i] for i in range(8)], dtype=float)
        raw = fit.copy()
        raw[:, 0] = [0.004, 1.251, 1.252, 2.25, 3.25, 4.25, 5.25, 6.25]
        raw[:, 1] = 41
        raw[:, 4] = [-1, 999, 999, -1, 999, -1, 999, -1]
        with patch.object(power, "_rotate_group", side_effect=lambda *a, **kw: raw.copy()):
            rows = power.rotate(fit, 6, 17)
            ordered = rows[rows[:, 0].argsort()]
            np.testing.assert_array_equal(ordered[:, 0], np.arange(1, 7) + 0.25)
            np.testing.assert_array_equal(ordered[:, 1], 40)
            np.testing.assert_array_equal(ordered[:, 4], [407, 400, 407, 400, 407, 400])
            picks = {power.rotate(fit, 1, seed)[0, 0] for seed in range(16)}
            self.assertGreater(len(picks), 1)
            self.assertTrue(picks.issubset(ordered[:, 0]))

    def test_insufficient_groups_or_no_new_features(self):
        exhausted = np.array([[1, i, 990, 50, 400 + i] for i in range(8)])
        for fit, count in [(toy_fit(7), 1), (toy_fit(15), 9), (exhausted, 1)]:
            with self.subTest(size=len(fit)), self.assertRaisesRegex(
                (ValueError, RuntimeError), r"\S"
            ):
                power.rotate(fit, count, 9)

    def test_invalid_fit_and_count(self):
        fit = toy_fit()
        repeated = fit.copy()
        repeated[-1, :4] = fit[0, :4]
        for invalid in [fit[0], fit[:, :4], fit.T, fit[:0], repeated]:
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                power.rotate(invalid, 1, 0)
        for value in [np.nan, np.inf, -np.inf, 1.001]:
            invalid = fit.copy()
            invalid[0, 4] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                power.rotate(invalid, 1, 0)
        for count in [True, 1.5, 0, -1, len(fit) + 1]:
            with self.subTest(count=count), self.assertRaises((TypeError, ValueError)):
                power.rotate(fit, count, 0)


class CliTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.fit = root / "fit.csv"
        self.output = root / "output.csv"
        self.source = root / "real"
        self.case = root / "rotated"
        np.savetxt(self.fit, toy_fit(), delimiter=",", fmt="%.2f")
        self.source.mkdir()
        meta = dict(dataset="power_plant_real", features=4, objective="regression", rows=99)
        (self.source / "case.json").write_text(json.dumps(meta))
        (self.source / "model.txt").write_bytes(b"model\n")
        (self.source / "calibration.csv").write_bytes(b"1,2,3,4\r\n")
        # No real evaluation rows are available to the generator.

    def invoke(self, *options, output=None):
        return subprocess.run(
            [sys.executable, power.__file__, "--fit", self.fit,
             "--output", output or self.output, "--count", "11", "--seed", "27",
             *options],
            cwd=self.fit.parent, capture_output=True, text=True,
        )

    def test_csv_with_and_without_case(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = power.rotate(toy_fit(), 11, 27)
        np.testing.assert_array_equal(np.loadtxt(self.output, delimiter=","), expected)
        for line in self.output.read_text().splitlines():
            for field in line.split(","):
                self.assertRegex(field, r"^-?\d+\.\d{2}$")
        self.output.unlink()
        result = self.invoke("--case-from", self.source, "--case-out", self.case)
        self.assertEqual(result.returncode, 0, result.stderr)
        np.testing.assert_array_equal(np.loadtxt(self.output, delimiter=","), expected)
        for name in ["model.txt", "calibration.csv"]:
            self.assertEqual((self.case / name).read_bytes(), (self.source / name).read_bytes())
        features = np.loadtxt(self.case / "rows.csv", delimiter=",")
        np.testing.assert_array_equal(features, expected[:, :4])
        meta = json.loads((self.case / "case.json").read_text())
        self.assertEqual(meta["dataset"], "power_plant_rotated")
        self.assertEqual(meta["rows"], 11)
        synthesis = json.loads((self.case / "synthesis.json").read_text())
        self.assertEqual(synthesis["seed"], 27)
        self.assertFalse(synthesis.get("centered"))

    def test_clean_failures_preserve_input(self):
        for options, output in [
            (["--case-from", self.source], self.output),
            (["--case-out", self.case], self.output),
            ([], self.fit),
            ([], self.output),
        ]:
            with self.subTest(options=options, output=output):
                if not options and output == self.output:
                    np.savetxt(self.fit, toy_fit(12), delimiter=",", fmt="%.2f")
                original = self.fit.read_bytes()
                result = self.invoke(*options, output=output)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertNotIn("Traceback", result.stderr)
                self.assertEqual(self.fit.read_bytes(), original)
                self.assertFalse(self.output.exists() and self.output.stat().st_size)
                self.assertFalse(self.case.exists())
