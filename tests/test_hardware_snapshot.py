"""Offline check that generated trials compile only the verified model bytes."""

import unittest

from scripts import bench_static, hardware

if __package__:
    from .test_hardware_generated import GeneratedTrials
else:
    from test_hardware_generated import GeneratedTrials


class ModelChangedDuringBuild(GeneratedTrials):
    def run_command(self, args, **kwargs):
        if args[:2] == ["cargo", "build"]:
            (self.root / "diabetes/model.txt").write_bytes(b"changed during build")
        return super().run_command(args, **kwargs)

    def test_model_changed_during_build_runs_no_benchmark(self):
        with self.assertRaisesRegex(bench_static.DriverError, "diabetes"):
            hardware.benchmark(self.root, "host-a", generated=True)
        self.build.assert_called_once()
        self.assertEqual(self.runs, [])
        self.assertNotIn(b"changed during build", self.models)
        self.assertFalse(self.summary.exists())


def load_tests(loader, tests, pattern):
    """Run only the test defined here, not the inherited GeneratedTrials tests."""
    return loader.loadTestsFromName("test_model_changed_during_build_runs_no_benchmark",
                                    ModelChangedDuringBuild)


if __name__ == "__main__":
    unittest.main()
