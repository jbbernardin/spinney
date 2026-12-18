"""The registry must bind exactly the models in the verified manifest."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts import bench_static


class VerifiedRegistryTests(unittest.TestCase):
    def test_missing_and_replaced_models_fail_before_generation(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            case = root / "case"
            case.mkdir()
            expected = {"case": hashlib.sha256(b"verified").hexdigest()}
            registry = root / "registry.rs"
            for changed in (False, True):
                if changed:
                    (case / "case.json").write_text("{}")
                    (case / "model.txt").write_bytes(b"wrong")
                with self.subTest(replaced=changed), self.assertRaises(bench_static.DriverError):
                    bench_static.write_registry(root, root / "absent", registry, models=expected)
                self.assertFalse(registry.exists())
