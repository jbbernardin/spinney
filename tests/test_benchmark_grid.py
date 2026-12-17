"""Check the benchmark grid without training or downloading data."""

import unittest
from collections import Counter
from itertools import product

from scripts.generate_benchmarks import ModelSpec, model_grid


class BenchmarkGridTests(unittest.TestCase):
    def test_exact_cartesian_product_without_duplicates(self):
        dimensions = product((100, 500, 2000), (31, 127, 255), (30, 200))
        expected = Counter(ModelSpec(*shape) for shape in dimensions)
        self.assertEqual(Counter(model_grid()), expected)
