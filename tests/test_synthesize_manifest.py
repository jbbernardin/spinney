"""Check the paired split, manifest and retry path without a native trainer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from scripts import synthesize_benchmarks as synth


class ManifestTests(unittest.TestCase):
    def test_missing_trainer_does_not_block_retry(self):
        rows = [synth.real.Row((i, i + 1, i + 2, i + 3), i + 4) for i in range(103)]
        with TemporaryDirectory() as tmp, \
                patch.object(synth.real, "archive_bytes", return_value=b"toy"), \
                patch.object(synth.real, "read_rows", return_value=rows), \
                patch.object(synth.real, "train") as train:
            target = Path(tmp) / "data"
            model = Mock()
            model.save_model.side_effect = lambda path: Path(path).write_text("num_leaves=31\n" * 100)
            model.num_trees.return_value = 100
            train.side_effect = [RuntimeError("missing trainer"), model]
            with self.assertRaisesRegex(RuntimeError, "missing trainer"):
                synth.generate(target, Path(tmp), True, 17)
            self.assertFalse(target.exists())
            synth.generate(target, Path(tmp), True, 17)
            report = json.loads((target / "manifest.json").read_text())
            self.assertEqual(report["seed"], 17)
            self.assertEqual(report["source"]["sha256"], synth.real.POWER.sha256)
            self.assertEqual(report["model"]["trained_on"], "fit.csv")
            self.assertEqual(report["real_rows"] % 2, 0)
            self.assertEqual(report["real_rows"], report["synthetic_rows"])
            for name in ("real", "synthetic", "fit"):
                table = (target / (name + ".csv")).read_text().splitlines()
                self.assertEqual(len(table), report[name + "_rows"])
