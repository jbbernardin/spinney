"""Offline power plant contracts using only toy observations and NumPy."""

import io
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import bench_static
from scripts import generate_real_benchmarks as real
from scripts import synthesize_benchmarks as synth


def observations():
    """Four separated regimes with unique hundredths in each column."""
    i = np.arange(1000)
    group, offset = divmod(i, 250)
    return np.column_stack([
        base + step * group + ((offset * scale) % 251) / 100
        for base, step, scale in [
            (5, 9, 1), (30, 12, 7), (1000, 6, 13), (90, -15, 23), (480, -15, 37)
        ]
    ])


def rows():
    return [real.Row(tuple(row[:-1]), row[-1]) for row in observations()]


def features(table):
    return set(map(tuple, table[:, :-1]))


class SplitTests(unittest.TestCase):
    def test_seeded_partition_of_distinct_features(self):
        data = rows()
        data += data[:100] + [real.Row(row.features, -1) for row in data[::5]]
        split = synth.split_rows(data, 71)
        self.assertEqual(split, synth.split_rows(data, 71))
        self.assertNotEqual(set(split.train), set(synth.split_rows(data, 72).train))
        parts = split.train, split.calibration, split.evaluation
        for part, size in zip(parts, (550, 50, 400)):
            self.assertAlmostEqual(len(part), size, delta=10)
            self.assertTrue(set(part).issubset(data))
        self.assertCountEqual(
            [row.features for part in parts for row in part],
            {row.features for row in data},
        )

    def test_too_few_groups(self):
        with self.assertRaises(ValueError):
            synth.split_rows(rows()[:2] * 10, 42)


class SynthesisTests(unittest.TestCase):
    def test_repeatable_new_feature_tuples(self):
        fit = observations()
        original = fit.copy()
        result = synth.synthesize(fit, count=733, seed=11)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, (733, 5))
        np.testing.assert_array_equal(fit, original)
        np.testing.assert_array_equal(result, synth.synthesize(fit, 733, 11))
        self.assertNotEqual(features(result), features(synth.synthesize(fit, 733, 12)))
        self.assertEqual(len(features(result)), 733)
        self.assertTrue(features(result).isdisjoint(features(fit)))

    def test_local_blocks_preserve_values_regimes_and_target(self):
        fit = observations()
        donors = [{value: i for i, value in enumerate(col)} for col in fit.T]
        result = synth.synthesize(fit, 800, 37)
        self.assertEqual(result.shape, (800, 5))
        same_regime = 0
        for row in result:
            ids = [column[value] for column, value in zip(donors, row)]
            self.assertEqual(sorted(Counter(ids).values()), [2, 3])
            same_regime += len({i // 250 for i in ids}) == 1
        # Independent block draws would agree only about a quarter of the time.
        self.assertGreater(same_regime, 0.95 * len(result))
        for column, values in zip(donors, result.T):
            counts = Counter(column[value] // 250 for value in values)
            for group in range(4):
                self.assertAlmostEqual(counts[group] / len(result), 0.25, delta=0.08)

    def test_exhaustion_counts_features_even_when_targets_differ(self):
        fit = np.array([[1., 2., 3., 4., 5.], [1., 2., 3., 6., 7.]])
        with self.assertRaises(ValueError):
            synth.synthesize(fit, 1, 9)


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)
        self.out = self.cache / "out"
        self.args = ["--cache", str(self.cache), "--offline", "--out", str(self.out),
                     "--seed", "71"]
        network = patch("urllib.request.urlopen", side_effect=AssertionError("network"))
        network.start()
        self.addCleanup(network.stop)

    def test_offline_miss_and_invalid_digest(self):
        for expected in (real.POWER.filename, "SHA-256"):
            errors = io.StringIO()
            with redirect_stderr(errors):
                self.assertNotEqual(synth.main(self.args), 0)
            self.assertIn(expected, errors.getvalue())
            (self.cache / real.POWER.filename).write_bytes(b"corrupt")

    def test_paired_cases_use_only_fit_for_training_and_synthesis(self):
        data = rows()
        data += data[::10]
        model = "num_leaves=31\n" * 100
        booster = Mock()
        booster.num_trees.return_value = 100
        booster.save_model.side_effect = lambda path: Path(path).write_text(model)
        with patch.object(real, "archive_bytes", return_value=b"toy") as archive, \
             patch.object(real, "read_rows", return_value=data) as read, \
             patch.object(real, "train", return_value=booster) as train:
            self.assertEqual(synth.main(self.args), 0)
        archive.assert_called_once_with(real.POWER, self.cache, True)
        power = next(d for d in real.datasets() if d.source == real.POWER)
        read.assert_called_once_with(power, b"toy")

        fit, held, generated = [
            np.loadtxt(self.out / f"{name}.csv", delimiter=",", comments=None)
            for name in ("fit", "real", "synthetic")
        ]
        split = synth.split_rows(data, 71)
        for table, part in [(fit, split.train), (held, split.evaluation)]:
            self.assertCountEqual(list(map(tuple, table)),
                                  [(*row.features, row.target) for row in part])
        train.assert_called_once_with(
            [real.Row(tuple(row[:-1]), row[-1]) for row in fit],
            objective="regression", trees=100, leaves=31, seed=71,
        )
        self.assertEqual(generated.shape, held.shape)
        np.testing.assert_array_equal(generated, synth.synthesize(fit, len(held), 71))

        cases = self.out / "cases"
        self.assertEqual(bench_static.case_dirs(cases),
                         [cases / "power_plant_real", cases / "power_plant_synthetic"])
        for name, table in [("real", held), ("synthetic", generated)]:
            case = cases / f"power_plant_{name}"
            self.assertEqual((case / "model.txt").read_text(), model)
            meta = json.loads((case / "case.json").read_text())
            self.assertTrue(meta["dataset"])
            for key, value in dict(objective="regression", trees=100, features=4,
                                   requested_leaves=31, leaves=31, rows=len(table)).items():
                self.assertEqual(meta[key], value)
            evaluation = np.loadtxt(case / "rows.csv", delimiter=",", comments=None)
            np.testing.assert_array_equal(evaluation, table[:, :-1])
            calibration = np.loadtxt(case / "calibration.csv", delimiter=",", comments=None)
            self.assertCountEqual(list(map(tuple, calibration)),
                                  [row.features for row in split.calibration])
        self.assertEqual((cases / "power_plant_real/calibration.csv").read_bytes(),
                         (cases / "power_plant_synthetic/calibration.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
