import unittest

import numpy as np

from scripts.audit_synthetic import _diagnostics


class ConstantColumns(unittest.TestCase):
    def test_repeated_decimal_excludes_pairs_in_either_input(self):
        x = np.arange(100)
        constant = np.column_stack((x, np.full(100, 0.1)))
        varying = np.column_stack((x, -x))
        for a, b in [(constant, varying), (varying, constant)]:
            result = _diagnostics(varying, a, b)
            self.assertIsNone(result["max_correlation_difference"])
