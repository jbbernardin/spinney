"""Run with Python unittest discovery, LightGBM 4.6.0 and NumPy."""

import tempfile
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np

from scripts.generate_fixtures import generate_fixtures


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def reached_splits(tree, leaves):
    """Pair each split with rows whose LightGBM leaf is below that split."""
    paths = {}
    stack = [(tree, [])]
    while stack:
        node, path = stack.pop()
        if "split_index" not in node:
            paths[node.get("leaf_index", 0)] = path
            continue
        for child in ("left_child", "right_child"):
            stack.append((node[child], path + [node]))
    for row, leaf in enumerate(leaves):
        for split in paths[leaf]:
            yield row, split


class FixtureContract(unittest.TestCase):
    def test_reference_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate_fixtures(root)
            cases = sorted(path for path in root.iterdir() if path.is_dir())
            self.assertTrue(cases, "generator wrote no case directories")
            coverage = set()
            for case in cases:
                with self.subTest(case=case.name):
                    coverage.update(self.check_case(case))
            required = {
                "regression", "binary", "1 leaf", "255 leaves",
                "NaN at None", "NaN at Zero", "NaN at NaN",
                "zero at Zero", "+inf", "-inf", "threshold",
            }
            self.assertFalse(required - coverage, f"missing cases: {required - coverage}")

            def files(directory):
                return {
                    path.relative_to(directory): path.read_bytes()
                    for path in directory.rglob("*") if path.is_file()
                }

            generated = files(root)
            checked_in = files(FIXTURES)
            self.assertEqual(generated.keys(), checked_in.keys())
            for name, data in generated.items():
                self.assertEqual(data, checked_in[name], f"stale fixture: {name}")

    def check_case(self, case):
        """Check saved values against the official reader and prediction API."""
        model = lgb.Booster(model_file=str(case / "model.txt"))
        inputs = np.loadtxt(case / "inputs.csv", delimiter=",", ndmin=2)
        self.assertGreater(len(inputs), 0)
        self.assertEqual(inputs.shape[1], model.num_feature())
        for raw, filename in [(True, "raw.csv"), (False, "transformed.csv")]:
            saved = np.loadtxt(case / filename, delimiter=",", ndmin=2)
            self.assertEqual(saved.shape, (len(inputs), 1))
            self.assertTrue(np.isfinite(saved).all())
            expected = model.predict(inputs, raw_score=raw, num_threads=1)
            if raw:
                np.testing.assert_array_equal(
                    saved[:, 0].view(np.uint64), expected.view(np.uint64)
                )
            else:
                np.testing.assert_allclose(saved[:, 0], expected, rtol=1e-12, atol=0)

        info = model.dump_model()
        objective = info["objective"].split()[0]
        self.assertIn(objective, {"regression", "binary"})
        leaves = model.predict(inputs, pred_leaf=True, num_threads=1)
        trees = info["tree_info"]
        self.assertEqual(leaves.shape, (len(inputs), len(trees)))
        coverage = set()
        for index, tree in enumerate(trees):
            self.assertEqual(tree["num_cat"], 0)
            count = tree["num_leaves"]
            if count == 1:
                coverage.add("1 leaf")
            if count == 255:
                coverage.add("255 leaves")
            for row, split in reached_splits(tree["tree_structure"], leaves[:, index]):
                self.assertEqual(split["decision_type"], "<=")
                coverage.add(objective)
                value = inputs[row, split["split_feature"]]
                missing = split["missing_type"]
                if np.isnan(value):
                    coverage.add(f"NaN at {missing}")
                if value == 0 and missing == "Zero":
                    coverage.add("zero at Zero")
                if np.isposinf(value):
                    coverage.add("+inf")
                if np.isneginf(value):
                    coverage.add("-inf")
                if np.isfinite(value) and value == split["threshold"]:
                    coverage.add("threshold")
        return coverage
