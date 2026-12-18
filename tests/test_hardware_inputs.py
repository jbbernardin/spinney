"""Check what can reach the native benchmark before any timing starts."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import hardware


class NativeInputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in hardware.INVENTORY:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(name)
        hardware.write_manifest(self.root)

    def test_linked_extra_case_cannot_reach_cargo(self):
        (self.root / "extra").symlink_to(self.root / "diabetes", target_is_directory=True)
        with patch("subprocess.run") as cargo, self.assertRaisesRegex(ValueError, "symlink"):
            hardware.benchmark(self.root, "test")
        cargo.assert_not_called()

    def test_existing_native_cache_cannot_reach_cargo(self):
        (self.root / "digits" / ".spinney-lleaves").mkdir()
        with patch("subprocess.run") as cargo, self.assertRaisesRegex(ValueError, "cache"):
            hardware.benchmark(self.root, "test")
        cargo.assert_not_called()
