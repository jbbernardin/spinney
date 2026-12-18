import unittest
from pathlib import Path

from scripts.select_fixed import select


class DriverRoundLimit(unittest.TestCase):
    def test_reject_overflow_before_reading_case(self):
        with self.assertRaisesRegex(ValueError, "u32"):
            select(Path("absent-case"), Path("unused-output"), 2**32 + 1)
