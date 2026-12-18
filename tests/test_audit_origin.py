"""Offline contracts for the fit-aware origin stress test."""

import io
import json
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split

from scripts import audit_origin as origin
from scripts import audit_synthetic as prior


def reference(fit, rows):
    """Brute-force oracle for tiny tables only."""
    scale = fit.std(axis=0)
    scale[np.ptp(fit, axis=0) == 0] = 1
    distances = [cdist((rows / scale)[:, :end], (fit / scale)[:, :end]).min(axis=1)
                 for end in (-1, None)]
    hits = [np.isin(column, values) for column, values in zip(rows.T, fit.T)]
    pairs = [[any((a[i], a[j]) == (b[i], b[j]) for b in fit) for a in rows]
             for i, j in combinations(range(rows.shape[1]), 2)]
    return np.column_stack([rows, *hits, *distances, *pairs])


class Inputs(unittest.TestCase):
    def test_exact_membership_and_independent_nearest_rows(self):
        fit = np.array([[0, 10, .1, 100], [1, 30, .1, 0], [3, 90, .1, 200]])
        rows = np.array([[0, 11, .1, 0], [1, 90, .1, 100],
                         [3, 10, .2, np.nextafter(200., 201.)], [-2, 30, .1, 200]])
        expected = reference(fit, rows)
        actual = origin.detector_inputs(fit, rows)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(actual[:, :8], expected[:, :8])
        np.testing.assert_array_equal(actual[:, 10:], expected[:, 10:])
        np.testing.assert_allclose(origin.detector_inputs(fit, rows[:1]), expected[:1],
                                   rtol=1e-12, atol=1e-12)

    def test_no_dense_query_by_fit_matrix(self):
        fit = np.arange(8192.).reshape(-1, 2)
        rows = fit + .5
        tracemalloc.start()
        try:
            result = origin.detector_inputs(fit, rows)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(result.shape, (4096, 7))
        # A single dense float64 distance matrix would require 128 MiB.
        self.assertLess(peak, 64 * 1024**2)


class Audit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.paths = [Path(directory.name) / f"{name}.csv"
                      for name in ("fit", "real", "synthetic")]
        x = np.arange(82.)
        self.real = np.column_stack((x, x % 5, x % 2))
        self.synthetic = self.real + [.375, 0, 100]
        self.fit = self.real[::2] + [.125, 0, 0]
        for path, table in zip(self.paths, (self.fit, self.real, self.synthetic)):
            np.savetxt(path, table, delimiter=",")

    def test_script_report_and_replay(self):
        fit, real, synthetic = map(str, self.paths)
        run = subprocess.run([sys.executable, origin.__file__, "--real", real,
                              "--seed", "17", "--synthetic", synthetic, "--fit", fit],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report, origin.audit(*self.paths, 17))
        for key, value in dict(seed=17, n_fit=41, n=82, train_per_class=41,
                               test_per_class=41, threshold=.55).items():
            self.assertEqual(report[key], value)
        self.assertIn("conditional", report["uncertainty"].lower())
        self.assertIn("privacy", report["caveat"].lower())
        self.assertEqual(set(report["detectors"]), {"random_forest", "hist_gradient_boosting"})
        for estimate in report["detectors"].values():
            self.assertEqual(estimate, dict(auc=1., folded=1., ci95=[1., 1.]))
        self.assertFalse(report["screen"])
        self.assertFalse(report["equivalent"])
        real, synthetic = [reference(self.fit, rows) for rows in (self.real, self.synthetic)]
        for index, view in enumerate(("features", "joint"), start=6):
            expected = ks_2samp(real[:, index], synthetic[:, index]).statistic
            self.assertAlmostEqual(report["nearest_fit_ks"][view], expected)

    def test_training_partition_scores_and_votes(self):
        rows = np.vstack((self.real, self.synthetic))
        labels = np.repeat([0, 1], 82)
        inputs = reference(self.fit, rows)
        for seed, mode in [(11, "reverse"), (2**32 - 1, "tied"), (23, "mixed")]:
            with self.subTest(mode=mode):
                train, test = train_test_split(np.arange(len(rows)), test_size=.5,
                                               stratify=labels, random_state=seed)
                fitted = []
                scored = {RandomForestClassifier: [], HistGradientBoostingClassifier: []}

                def fit(model, X, y):
                    fitted.append(type(model))
                    self.assertEqual(model.random_state, seed)
                    if isinstance(model, RandomForestClassifier):
                        self.assertEqual(model.n_estimators, 240)
                    order = np.argsort(X[:, 0])
                    expected = train[np.argsort(rows[train, 0])]
                    np.testing.assert_allclose(X[order], inputs[expected], rtol=1e-12, atol=1e-12)
                    np.testing.assert_array_equal(np.asarray(y)[order], labels[expected])
                    return model

                def scores(cls, X):
                    if mode == "reverse" and cls is RandomForestClassifier:
                        return np.where(X[:, 2] > 50, .1, .3)
                    if mode == "mixed" and cls is HistGradientBoostingClassifier:
                        return (X[:, 0] % 7) / 20
                    return np.full(len(X), .2)

                def margin(model, X):
                    scored[type(model)].extend(X)
                    return scores(type(model), X)

                def proba(model, X):
                    p = margin(model, X)
                    return np.column_stack((1 - p, p))

                rf, hist = RandomForestClassifier, HistGradientBoostingClassifier
                with patch.object(rf, "fit", fit), patch.object(hist, "fit", fit), \
                     patch.object(rf, "predict_proba", proba), \
                     patch.object(hist, "predict_proba", proba), \
                     patch.object(hist, "decision_function", margin):
                    report = origin.audit(*self.paths, seed)
                self.assertCountEqual(fitted, [rf, hist])
                votes = []
                for name, cls in [("random_forest", rf), ("hist_gradient_boosting", hist)]:
                    actual = np.array(scored[cls])
                    expected = inputs[test]
                    np.testing.assert_allclose(actual[actual[:, 0].argsort()],
                                               expected[expected[:, 0].argsort()],
                                               rtol=1e-12, atol=1e-12)
                    negative, positive = [scores(cls, inputs[test[labels[test] == label]])
                                          for label in (0, 1)]
                    vote = prior.estimate(negative, positive, seed)
                    self.assertEqual(report["detectors"][name], vote)
                    votes.append(vote)
                for key, flag in prior.decisions(votes).items():
                    self.assertIs(report[key], flag)

    def test_invalid_seeds(self):
        for seed in (-1, 2**32):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                origin.audit(*self.paths, seed)

    def test_invalid_tables(self):
        f, r, s = self.fit, self.real, self.synthetic
        for tables in [(f, r, s[:-2]), (f, r[:-1], s[:-1]), (f, r[:2], s[:2]),
                       (f[:, :2], r, s), (f[:, :1], r[:, :1], s[:, :1]),
                       (f, r, s * np.nan), (f, r, np.full_like(s, np.inf)),
                       (f[:0], r, s)]:
            with self.subTest(shapes=[a.shape for a in tables]), self.assertRaises(ValueError):
                for path, table in zip(self.paths, tables):
                    np.savetxt(path, table, delimiter=",")
                origin.audit(*self.paths, 0)

    def test_feature_overlap_even_with_changed_target(self):
        for i in range(3):
            for j in range(i, 3):
                tables = [a.copy() for a in (self.fit, self.real, self.synthetic)]
                tables[j][1] = tables[i][0] + [0, 0, 999]
                for path, table in zip(self.paths, tables):
                    np.savetxt(path, table, delimiter=",")
                with self.subTest(i=i, j=j), self.assertRaises(ValueError):
                    origin.audit(*self.paths, 17)

    def test_cli_errors(self):
        fit, real, synthetic = map(str, self.paths)
        args = ["--fit", fit, "--real", real, "--synthetic", synthetic]
        self.paths[0].write_text("a,b,c\n")
        for extra in ([], ["--seed", "bad"], ["--seed", "0"]):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                try:
                    code = origin.main(args + extra)
                except SystemExit as exc:
                    code = exc.code
            self.assertEqual(code, 2)
            self.assertEqual(out.getvalue(), "")
            self.assertTrue(err.getvalue().strip())
