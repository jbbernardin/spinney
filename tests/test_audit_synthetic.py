"""Offline fidelity contracts using only generated tables."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from scripts import audit_synthetic as audit


MODELS = {
    "logistic": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}


class Statistics(unittest.TestCase):
    def test_ties_reversal_and_uncertainty(self):
        # One tie and one win in four negative-positive pairs.
        negative = np.tile([1., 3.], 32)
        positive = np.tile([1., 2.], 32)
        result = audit.estimate(negative, positive, 42)
        self.assertEqual(result, audit.estimate(negative, positive, 42))
        self.assertEqual(result["auc"], 0.375)
        self.assertEqual(result["folded"], 0.625)
        low, high = result["ci95"]
        # DeLong SE is about 0.05. Allow for bootstrap sampling and discreteness.
        self.assertTrue(0.20 < low < 0.34 and 0.41 < high < 0.55)
        tied = audit.estimate(np.ones(32), np.ones(32), 42)
        self.assertEqual(tied["auc"], 0.5)
        self.assertEqual(list(tied["ci95"]), [0.5, 0.5])

    def test_screen_and_equivalence_use_both_directions(self):
        good = dict(auc=0.51, folded=0.51, ci95=[0.47, 0.54])
        for auc, interval, screen, equivalent in [
            (0.50, [0.45, 0.55], True, True),
            (0.55, [0.48, 0.61], True, False),
            (0.49, [0.43, 0.53], True, False),
            (0.44, [0.39, 0.49], False, False),
            (0.56, [0.51, 0.61], False, False),
        ]:
            with self.subTest(auc=auc):
                other = dict(auc=auc, folded=max(auc, 1 - auc), ci95=interval)
                flags = audit.decisions([good] * 4 + [other, good])
                self.assertIs(flags["screen"], screen)
                self.assertIs(flags["equivalent"], equivalent)

    def test_evaluation_uses_held_out_continuous_scores(self):
        # Training is separable. All test scores are below the decision
        # threshold, but their rankings are exactly reversed.
        split = audit.Split(*[np.arange(i, i + 20.)[:, None]
                              for i in (-30, 10, -60, -90)])
        result = audit.evaluate(LogisticRegression(), split, 7)
        self.assertEqual(result["auc"], 0.0)
        self.assertEqual(result["folded"], 1.0)


class Audit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.paths = [Path(directory.name) / f"{name}.csv"
                      for name in ("fit", "real", "synthetic")]
        x = np.arange(-80., 80.)
        self.fit = np.column_stack((x[::4] + .25, x[::4], x[::4] % 2))
        self.real = np.column_stack((x, x, x % 2))
        self.synthetic = np.column_stack((x + .125, -x, 100 + x % 2))
        self.tables = [self.fit, self.real, self.synthetic]
        for path, rows in zip(self.paths, self.tables):
            np.savetxt(path, rows, delimiter=",")

    def cli(self):
        fit, real, synthetic = map(str, self.paths)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = audit.main(["--synthetic", synthetic, "--seed", "37",
                                   "--fit", fit, "--real", real])
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_report_and_controls(self):
        code, out, err = self.cli()
        self.assertEqual(code, 0, err)
        report = json.loads(out)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report, audit.audit(*self.paths, seed=37))
        self.assertEqual(report["seed"], 37)
        self.assertEqual(report["n"], 160)
        self.assertEqual(report["threshold"], 0.55)
        self.assertIs(report["screen"], False)
        self.assertIs(report["equivalent"], False)
        for name, size in [("primary", 80), ("real_vs_real", 40), ("shuffled", 80)]:
            comparison = report[name]
            self.assertEqual(comparison["train_per_class"], size)
            self.assertEqual(comparison["test_per_class"], size)
            for view in ("features", "joint"):
                for model in MODELS:
                    result = comparison[view][model]
                    auc = result["auc"]
                    self.assertTrue(0 <= auc <= 1)
                    self.assertAlmostEqual(result["folded"], max(auc, 1 - auc))
                    low, high = result["ci95"]
                    self.assertTrue(0 <= low <= high <= 1)
        primary = report["primary"]
        self.assertGreater(primary["joint"]["logistic"]["auc"], .99)
        self.assertGreater(primary["features"]["random_forest"]["auc"], .9)
        self.assertGreater(report["shuffled"]["features"]["random_forest"]["auc"], .8)

    def test_diagnostics_and_fit_isolation(self):
        report = audit.audit(*self.paths, seed=17)
        diag = report["diagnostics"]
        np.testing.assert_allclose(diag["ks"], [
            ks_2samp(a, b).statistic for a, b in zip(self.real.T, self.synthetic.T)
        ])
        self.assertAlmostEqual(diag["max_correlation_difference"], 2.)
        for name, rows in [("real", self.real), ("synthetic", self.synthetic)]:
            distances = cdist(rows[:, :-1], self.fit[:, :-1])
            self.assertAlmostEqual(diag["nearest_fit"][name],
                                   np.median(distances.min(axis=1)))
        np.savetxt(self.paths[0], self.fit + 1000, delimiter=",")
        changed = audit.audit(*self.paths, seed=17)
        for key in ("primary", "real_vs_real", "shuffled"):
            self.assertEqual(report[key], changed[key])
        self.assertNotEqual(diag["nearest_fit"], changed["diagnostics"]["nearest_fit"])

    def test_raw_partitions_before_learning(self):
        def rows(matrix):
            return set(map(tuple, matrix))

        def inspect(seed):
            seen = set()
            partitions = set()

            def record(model, split, seed):
                classifier = model[-1] if isinstance(model, Pipeline) else model
                with self.assertRaises(NotFittedError):
                    check_is_fitted(model)
                a, b = split.train_a, split.train_b
                c, d = split.test_a, split.test_b
                width = a.shape[1]
                self.assertIn(width, (2, 3))
                real = rows(self.real[:, :width])
                synthetic = rows(self.synthetic[:, :width])
                for block in (b, c, d):
                    self.assertEqual(block.shape, a.shape)
                if len(a) == 40:
                    kind = "real_vs_real"
                    self.assertEqual(rows(np.vstack((a, b, c, d))), real)
                else:
                    self.assertEqual(len(a), 80)
                    self.assertEqual(rows(np.vstack((a, c))), real)
                    if rows(b) <= synthetic:
                        kind = "primary"
                        self.assertEqual(rows(np.vstack((b, d))), synthetic)
                        # Reusing one permutation would pair every row by index.
                        self.assertNotEqual(set(a[:, 0]), set(b[:, 0] - .125))
                        partitions.add(tuple(sorted(a[:, 0])))
                    else:
                        kind = "shuffled"
                        for original, shuffled in ((a, b), (c, d)):
                            np.testing.assert_array_equal(np.sort(original, axis=0),
                                                          np.sort(shuffled, axis=0))
                            self.assertLess(len(rows(original) & rows(shuffled)), 10)
                            self.assertLess(abs(np.corrcoef(shuffled.T)[0, 1]), .6)
                            if width == 3:
                                self.assertFalse(np.array_equal(original[:, 2], shuffled[:, 2]))
                seen.add((kind, width, type(classifier)))
                if kind != "primary":
                    return dict(auc=.9, folded=.9, ci95=[.8, .99])
                return dict(auc=.5, folded=.5, ci95=[.46, .54])

            with patch.object(audit, "evaluate", side_effect=record):
                report = audit.audit(*self.paths, seed=seed)
            self.assertEqual(seen, {(kind, width, model)
                                    for kind in ("primary", "real_vs_real", "shuffled")
                                    for width in (2, 3) for model in MODELS.values()})
            self.assertIs(report["screen"], True)
            self.assertIs(report["equivalent"], True)
            return partitions

        self.assertNotEqual(inspect(17), inspect(18))

    def reject(self, index, data):
        path = self.paths[index]
        np.savetxt(path, data, delimiter=",")
        try:
            with self.assertRaisesRegex(ValueError, r"\S"):
                audit.audit(*self.paths, seed=17)
        finally:
            np.savetxt(path, self.tables[index], delimiter=",")

    def test_duplicate_features_even_with_different_targets(self):
        for i, table in enumerate(self.tables):
            for j in range(i + 1):
                with self.subTest(table=i, source=j):
                    bad = table.copy()
                    bad[-1, :-1] = self.tables[j][0, :-1]
                    bad[-1, -1] = -999
                    self.reject(i, bad)

    def test_nonfinite_features_and_targets(self):
        for i, table in enumerate(self.tables):
            for column, value in [(0, np.nan), (1, np.inf), (-1, -np.inf)]:
                with self.subTest(table=i, column=column):
                    bad = table.copy()
                    bad[0, column] = value
                    self.reject(i, bad)

    def test_incompatible_shapes(self):
        self.reject(1, self.real[:-2])
        self.reject(0, self.fit[:, :2])
        np.savetxt(self.paths[1], self.real[:-1], delimiter=",")
        self.reject(2, self.synthetic[:-1])

    def test_invalid_cli_has_no_report(self):
        self.paths[0].write_text("x,y,target\n1,2,3\n")
        code, out, err = self.cli()
        self.assertNotEqual(code, 0)
        self.assertEqual(out.strip(), "")
        self.assertTrue(err.strip())
        self.assertNotIn("Traceback", err)
