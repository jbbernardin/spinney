import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import optimized


class MatrixFailure(unittest.TestCase):
    def test_input_recheck_after_failed_build(self):
        with patch.object(optimized, "verify", side_effect=[{}, {"changed": "digest"}]), \
                patch.object(optimized, "_measure", side_effect=OSError("build failed")):
            with self.assertRaisesRegex(ValueError, "digests changed") as caught:
                optimized.benchmark(Path("inputs"), "runner")
            self.assertIsInstance(caught.exception.__context__, OSError)
