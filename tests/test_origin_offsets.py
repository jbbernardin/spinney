import unittest

import numpy as np

from scripts.audit_origin import detector_inputs


class OriginDistance(unittest.TestCase):
    def test_large_common_offset(self):
        base = 1e16
        fit = [[base, 1.0], [base + 2, 1.0]]
        query = [[base + 4, 1.0]]
        np.testing.assert_allclose(detector_inputs(fit, query)[:, 4:6], [[2, 2]])

    def test_distance_is_independent_of_fit_order(self):
        fit = [[1e18, 0], [0, 0]]
        query = [[1, 0], [8, 0]]
        for source in (fit, fit[::-1]):
            actual = detector_inputs(source, query)[:, 4:6]
            np.testing.assert_allclose(actual, [[2e-18, 2e-18], [16e-18, 16e-18]], atol=0)

    def test_out_of_range_variance_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "variance"):
            detector_inputs([[0, 1], [1e-200, 1]], [[0, 1]])
