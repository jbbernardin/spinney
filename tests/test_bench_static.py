"""Run the driver offline, substituting a Rust contract probe for timing."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts/bench_static.py"
REGISTRY = "SPINNEY_BENCH_STATIC_REGISTRY"


def model(left):
    tree = f"""Tree=0
num_leaves=2
num_cat=0
split_feature=0
threshold=0
decision_type=0
left_child=-1
right_child=-2
leaf_value={left} 5
is_linear=0
shrinkage=1


"""
    return f"""tree
version=v4
num_class=1
num_tree_per_iteration=1
max_feature_idx=0
objective=binary sigmoid:1
feature_names=x
feature_infos=[-1:1]
tree_sizes={len(tree)}

{tree}end of trees
"""


# Record process boundaries. Use the actual example for all generated Rust.
# Simulate a future CLI by stripping the requested flag before calling it.
SHIM = """
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
env = os.environ
registry = env.get("SPINNEY_BENCH_STATIC_REGISTRY")
name = Path(sys.argv[0]).name
with open(env["LOG"], "a") as log:
    print(json.dumps([name, args, registry, env.get("SPINNEY_BENCH_DIR")]), file=log)
if name == "static_trees":
    if "--block-trees" in args:
        i = args.index("--block-trees")
        del args[i:i+2]
    os.execv(env["EXAMPLE"], [env["EXAMPLE"], *args])
if args[0] == "build":
    assert not registry
    assert args[args.index("--example")+1] == "static_trees"
    for profile in ("release", "debug"):
        exe = Path(env["CARGO_TARGET_DIR"]) / profile / "examples/static_trees"
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(Path(sys.argv[0]).read_bytes())
        exe.chmod(0o755)
    if any(a.startswith("--message-format") for a in args):
        print(json.dumps(dict(reason="compiler-artifact", target=dict(name="static_trees",
            kind=["example"]), executable=str(exe))))
elif args[:3] == ["bench", "--bench", "baselines"]:
    assert Path(registry).is_file()
    assert Path(env["SPINNEY_BENCH_DIR"]).samefile(env["SPINNEY_TEST_STATIC_CASES"])
    if env.get("FAIL_BENCH"):
        sys.exit(23)
    env.pop("CARGO_TARGET_DIR")
    os.execv(env["REAL_CARGO"], ["cargo", "test", "--offline", "--test",
        "static_benchmark", "compiled_study", "--", "--exact"])
else:
    sys.exit("unexpected cargo arguments")
"""


class StaticBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = dict(os.environ, CARGO_NET_OFFLINE="true")
        for key in list(cls.env):
            if key.startswith("SPINNEY_"):
                del cls.env[key]
        cls.env.pop("CARGO_TARGET_DIR", None)
        output = subprocess.check_output(
            ["cargo", "build", "--offline", "--example", "static_trees",
             "--message-format=json"], cwd=ROOT, env=cls.env, text=True)
        cls.example = next(item["executable"] for item in map(json.loads, output.splitlines())
                           if item.get("target", {}).get("name") == "static_trees"
                           and item.get("executable"))

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        self.cases = self.tmp / "cases with spaces"
        self.log = self.tmp / "calls"
        cargo = self.tmp / "cargo"
        cargo.write_text(f"#!{sys.executable}\n" + SHIM)
        cargo.chmod(0o755)
        for name, left in [("a", -3), ('b "#', 7)]:
            case = self.cases / name
            case.mkdir(parents=True)
            (case / "model.txt").write_text(model(left))
            (case / "rows.csv").write_text("-1\n1\n")
            (case / "case.json").write_text(json.dumps(dict(
                dataset=name, trees=1, features=1, rows=2, leaves=2)))
            (case / "registry.rs").write_text('compile_error!("case code");')
        (self.cases / "ignored").mkdir()
        (self.cases / "ignored/model.txt").write_text("invalid")

    def invoke(self, *args, **extra):
        env = dict(self.env, PATH=str(self.tmp) + os.pathsep + os.environ["PATH"],
                   LOG=str(self.log), REAL_CARGO=shutil.which("cargo"),
                   EXAMPLE=self.example, SPINNEY_TEST_STATIC_CASES=str(self.cases),
                   CARGO_TARGET_DIR=str(self.tmp / "target"), **extra)
        return subprocess.run([sys.executable, DRIVER, *args], cwd=ROOT,
                              env=env, text=True, capture_output=True)

    def calls(self):
        return list(map(json.loads, self.log.read_text().splitlines())) if self.log.exists() else []

    def test_same_run_and_return_to_default(self):
        for block in [None, "13"]:
            self.log.unlink(missing_ok=True)
            options = ["--block-trees", block] if block else []
            criterion = ["--", "--test", "a filter"]
            result = self.invoke("--bench-dir", self.cases, *options, *criterion,
                                 **({"SPINNEY_TEST_BLOCK": block} if block else {}))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = self.calls()
            self.assertEqual([c[0] for c in calls],
                             ["cargo", "static_trees", "static_trees", "cargo"])
            self.assertEqual(calls[0][1][0], "build")
            for _, args, _, _ in calls[1:3]:
                self.assertEqual([arg for arg in args if arg in options], options)
                self.assertEqual(len(args), len(options) + 1)
            _, args, registry, directory = calls[-1]
            self.assertEqual(args, ["bench", "--bench", "baselines", *criterion])
            self.assertTrue(self.cases.samefile(directory))
            self.assertFalse(Path(registry).is_relative_to(self.cases))
            self.assertFalse(Path(registry).exists())
        subprocess.run(["cargo", "test", "--offline", "--test", "static_benchmark",
                        "default_study", "--", "--exact"], cwd=ROOT, env=self.env, check=True)

    def test_requires_explicit_nonempty_directory(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        for args in [[], ["--bench-dir", empty], ["--bench-dir", empty / "missing"]]:
            result = self.invoke(*args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dir", result.stderr.lower())
            self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(any(c[1][0] == "bench" for c in self.calls()))

    def test_missing_registry_fails_the_build(self):
        result = subprocess.run(
            ["cargo", "check", "--offline", "--test", "static_benchmark"],
            env=dict(self.env, **{REGISTRY: str(self.tmp / "absent.rs")}),
            cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("absent.rs", result.stderr)

    def test_generator_failure_aborts_before_bench(self):
        (self.cases / "a/model.txt").write_text("invalid")
        result = self.invoke("--bench-dir", self.cases)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(any(c[0] == "static_trees" for c in self.calls()))
        self.assertFalse(any(c[1][0] == "bench" for c in self.calls()))

    def test_bench_failure_propagates_and_cleans_up(self):
        result = self.invoke("--bench-dir", self.cases, FAIL_BENCH="1")
        self.assertNotEqual(result.returncode, 0)
        calls = self.calls()
        self.assertTrue(calls)
        self.assertEqual(calls[-1][1][:3], ["bench", "--bench", "baselines"])
        self.assertFalse(Path(calls[-1][2]).exists())


if __name__ == "__main__":
    unittest.main()
