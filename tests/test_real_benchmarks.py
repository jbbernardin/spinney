"""Offline contracts for real workloads. All archive contents are synthetic."""

import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import generate_real_benchmarks as real


BANK = real.Source(267, "banknote+authentication.zip",
                   "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227")
WINE = real.Source(186, "wine+quality.zip",
                   "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4")
POWER = real.Source(294, "combined+cycle+power+plant.zip",
                    "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a")
NOTE = "data_banknote_authentication.txt"
RED = "winequality-red.csv"
WHITE = "winequality-white.csv"
BOOK = "CCPP/Folds5x2_pp.xlsx"
HEADER = ('"fixed acidity";"volatile acidity";"citric acid";"residual sugar";'
          '"chlorides";"free sulfur dioxide";"total sulfur dioxide";"density";'
          '"pH";"sulphates";"alcohol";"quality"\n')
COLUMNS = ("AT", "V", "AP", "RH", "PE")


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def pinned(source, data):
    return replace(source, sha256=hashlib.sha256(data).hexdigest())


def workbook(rows):
    """Expose two sheets through the usual openpyxl read interfaces."""
    module = MagicMock()
    book = module.load_workbook.return_value
    first, second = MagicMock(), MagicMock()
    for sheet, values in [(first, [COLUMNS, *rows]), (second, [COLUMNS, (9,) * 5])]:
        sheet.iter_rows.return_value = values
        sheet.values = values
    book.worksheets = [first, second]
    book.__iter__.return_value = book.worksheets
    book.active = second
    return module


def cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = real.main(list(args))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class OfflineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        network = patch("urllib.request.urlopen", side_effect=AssertionError("network"))
        self.urlopen = network.start()
        self.addCleanup(network.stop)

    def test_catalog(self):
        tables = real.datasets()
        self.assertEqual(tables, real.datasets())
        self.assertEqual(len({table.name for table in tables}), 4)
        self.assertTrue(all(table.name.strip() for table in tables))
        self.assertCountEqual(
            [(d.source, d.member, d.objective, d.features) for d in tables],
            [(BANK, NOTE, "binary", 4), (WINE, RED, "regression", 11),
             (WINE, WHITE, "regression", 11), (POWER, BOOK, "regression", 4)],
        )

    def test_download_and_cache(self):
        data = zipped({NOTE: "1,2,3,4,1"})
        source = pinned(BANK, data)
        cache = self.root / "new"
        self.urlopen.side_effect = [io.BytesIO(data)]
        self.assertEqual(real.archive_bytes(source, cache, False), data)
        request = self.urlopen.call_args.args[0]
        self.assertEqual(getattr(request, "full_url", request),
                         "https://archive.ics.uci.edu/static/public/267/banknote+authentication.zip")
        self.assertEqual((cache / source.filename).read_bytes(), data)
        for offline in (True, False):
            self.assertEqual(real.archive_bytes(source, cache, offline), data)
        self.urlopen.assert_called_once()

    def test_bad_download_is_not_cached(self):
        self.urlopen.side_effect = [io.BytesIO(b"bad")]
        with self.assertRaisesRegex(ValueError, r"(?i)sha-?256|checksum|digest"):
            real.archive_bytes(BANK, self.root, False)
        self.assertFalse((self.root / BANK.filename).exists())

    def test_prefilled_cache_is_reverified(self):
        path = self.root / BANK.filename
        path.write_bytes(b"original")
        source = pinned(BANK, b"original")
        self.assertEqual(real.archive_bytes(source, self.root, True), b"original")
        path.write_bytes(b"tampered")
        for offline in (True, False):
            with self.assertRaisesRegex(ValueError, r"(?i)sha-?256|checksum|digest"):
                real.archive_bytes(source, self.root, offline)
        self.urlopen.assert_not_called()

    def test_offline_miss(self):
        with self.assertRaises(FileNotFoundError) as error:
            real.archive_bytes(WINE, self.root, True)
        self.assertIn(WINE.filename, str(error.exception))
        self.urlopen.assert_not_called()

    def test_cli_options(self):
        with patch.object(real, "generate") as generate:
            code, _, err = cli("--cache", str(self.root), "--offline")
            self.assertEqual(code, 0, err)
            args = generate.call_args
            passed = dict(zip(("output", "cache", "offline"), args.args))
            passed.update(args.kwargs)
            self.assertEqual(Path(passed["output"]).resolve(),
                             Path("target/real-benchmarks").resolve())
            self.assertEqual(passed["cache"], self.root)
            self.assertTrue(passed["offline"])

    def test_cli_help_and_required_cache(self):
        code, out, _ = cli("--help")
        self.assertEqual(code, 0)
        for flag in ("--cache", "--output", "--offline"):
            self.assertIn(flag, out)
        code, _, err = cli("--offline")
        self.assertNotEqual(code, 0)
        self.assertIn("--cache", err)

    def test_cli_offline_errors(self):
        args = ("--cache", str(self.root), "--offline", "--output", str(self.root / "out"))
        for pattern in (r"(?i)offline|missing|not found", r"(?i)sha-?256|checksum|digest"):
            code, _, err = cli(*args)
            self.assertNotEqual(code, 0)
            self.assertRegex(err, pattern)
            self.assertIn(".zip", err)
            self.assertNotIn("Traceback", err)
            for source in (BANK, WINE, POWER):
                (self.root / source.filename).write_bytes(b"invalid")
        self.urlopen.assert_not_called()


class ReadingTests(unittest.TestCase):
    def setUp(self):
        self.tables = {d.member: d for d in real.datasets()}

    def test_exact_members_and_column_order(self):
        data = zipped({
            "../stray": "ignored",
            "nested/" + NOTE: "wrong",
            NOTE: "-1.25,2,3,4,0\r\n5,6,7,8,1",
            RED: HEADER + "1;2;3;4;5;6;7;8;9;10;11;6\n",
            WHITE: HEADER + "1;2;3;4;5;6;7;8;9;10;11.5;7\n",
        })
        with patch.object(zipfile.ZipFile, "extractall", side_effect=AssertionError), \
             patch.object(zipfile.ZipFile, "extract", side_effect=AssertionError):
            self.assertEqual(real.read_rows(self.tables[NOTE], data),
                             [real.Row((-1.25, 2, 3, 4), 0), real.Row((5, 6, 7, 8), 1)])
            for member, last, target in [(RED, 11, 6), (WHITE, 11.5, 7)]:
                self.assertEqual(real.read_rows(self.tables[member], data),
                                 [real.Row((*range(1, 11), last), target)])

    def test_missing_member(self):
        with self.assertRaises(ValueError) as error:
            real.read_rows(self.tables[WHITE], zipped({RED: HEADER}))
        self.assertIn(WHITE, str(error.exception))

    def test_invalid_text_rows(self):
        for member, text in [
            (NOTE, ""), (NOTE, "1,2,3,0"), (NOTE, "1,2,3,4,5,1"),
            (NOTE, "1,2,3,4,2"), (NOTE, "1,2,3,4,0\n1,NaN,3,4,1"),
            (NOTE, "1,,3,4,1"), (RED, HEADER), (RED, HEADER + "1;2;3;4;5"),
            (WHITE, HEADER + "1;2;3;4;5;6;7;8;9;10;11;inf"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                real.read_rows(self.tables[member], zipped({member: text}))

    def test_first_sheet_even_when_another_is_active(self):
        module = workbook([(1.5, 2, 3, 4, 450), (5, 6, 7, 8, 460)])
        with patch.dict(sys.modules, openpyxl=module):
            rows = real.read_rows(self.tables[BOOK], zipped({BOOK: b"mock book"}))
        self.assertEqual(rows, [real.Row((1.5, 2, 3, 4), 450), real.Row((5, 6, 7, 8), 460)])

    def test_invalid_sheet(self):
        for row in [(1, 2, 3, 4), (1, 2, None, 4, 5), (1, 2, 3, 4, float("-inf"))]:
            with self.subTest(row=row), patch.dict(sys.modules, openpyxl=workbook([row])):
                with self.assertRaises(ValueError):
                    real.read_rows(self.tables[BOOK], zipped({BOOK: b"mock book"}))

    def test_optional_dependency(self):
        with patch.dict(sys.modules, openpyxl=None):
            with self.assertRaisesRegex(RuntimeError, "openpyxl"):
                real.read_rows(self.tables[BOOK], zipped({BOOK: b"mock book"}))
            self.assertEqual(real.read_rows(self.tables[NOTE], zipped({NOTE: "1,2,3,4,0"})),
                             [real.Row((1, 2, 3, 4), 0)])


def check_partitions(test, train, evaluation, calibration):
    for rows in (train, evaluation, calibration):
        test.assertTrue(rows)
    test.assertLessEqual(len(evaluation), 256)
    test.assertTrue(set(train).isdisjoint(evaluation))
    test.assertTrue(set(train).isdisjoint(calibration))
    test.assertTrue(set(evaluation).isdisjoint(calibration))


class SplitTests(unittest.TestCase):
    def test_seeded_groups_preserve_multiplicity_and_labels(self):
        rows = [real.Row((i, i % 7), label) for label in (0, 1, 1) for i in range(1500)]
        split = real.split_rows(list(rows), 42)
        self.assertEqual(split, real.split_rows(list(rows), 42))
        other = real.split_rows(list(rows), 43)
        self.assertNotEqual(set(split.evaluation), set(other.evaluation))
        self.assertCountEqual(split.train + split.evaluation + split.calibration, rows)
        check_partitions(self, *([r.features for r in group] for group in
                                 (split.train, split.evaluation, split.calibration)))

    def test_too_few_distinct_vectors(self):
        rows = [real.Row((i % 2,), i) for i in range(30)]
        with self.assertRaises(ValueError):
            real.split_rows(rows, 42)


def features_csv(path):
    with path.open(newline="") as handle:
        return [tuple(map(float, row)) for row in csv.reader(handle)]


class GenerationTests(unittest.TestCase):
    def test_offline_cases_with_real_writer(self):
        tables = real.datasets()
        expected = {}
        files = {BANK: {}, WINE: {}, POWER: {}}
        for index, table in enumerate(tables):
            rows = [(*range(i, i + table.features), i % 2 if table.source == BANK else i % 8)
                    for i in range(index * 100, index * 100 + 60)]
            expected[table.name] = (table, rows)
            if table.member == BOOK:
                module = workbook(rows)
                content = b"mock book"
            else:
                separator = "," if table.source == BANK else ";"
                content = "" if table.source == BANK else HEADER
                content += "".join(separator.join(map(str, row)) + "\n" for row in rows)
            files[table.source][table.member] = content

        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            output = cache / "cases"
            sources = {}
            for source, members in files.items():
                data = zipped(members)
                (cache / source.filename).write_bytes(data)
                sources[source] = pinned(source, data)
            local = tuple(replace(d, source=sources[d.source]) for d in tables)
            calls = []

            def fake_train(rows, *, objective, trees, leaves, seed):
                index = len(calls)
                calls.append((list(rows), objective, trees, leaves, seed))
                booster = MagicMock()
                booster.num_trees.return_value = trees
                booster.save_model.side_effect = lambda path: Path(path).write_text(
                    f"test_id={index}\n" + f"num_leaves={leaves - 1}\n" * trees
                )
                return booster

            writer = real.generate_benchmarks._write_case
            with patch.object(real, "datasets", return_value=local), \
                 patch.object(real, "train", side_effect=fake_train), \
                 patch.object(real.generate_benchmarks, "_write_case", wraps=writer) as write, \
                 patch.dict(sys.modules, openpyxl=module), \
                 patch("urllib.request.urlopen", side_effect=AssertionError("network")):
                code, _, err = cli("--offline", "--cache", str(cache), "--output", str(output))
            self.assertEqual(code, 0, err)
            self.assertEqual(write.call_count, 8)
            self.assertEqual(len(calls), 8)
            manifest = json.loads((output / "manifest.json").read_text())
            for source in sources.values():
                self.assertIn(source.filename, json.dumps(manifest))
                self.assertIn(source.sha256, json.dumps(manifest))
            cases = manifest["cases"]
            self.assertEqual(len(set(cases)), 8)
            self.assertCountEqual(cases, [p.name for p in output.iterdir() if p.is_dir()])
            shapes = []
            partitions = {}
            for name in cases:
                case = output / name
                meta = json.loads((case / "case.json").read_text())
                dataset = meta["dataset"]
                table, original = expected[dataset]
                index = int((case / "model.txt").read_text().splitlines()[0].split("=")[1])
                training, objective, trees, leaves, seed = calls[index]
                shapes.append((dataset, trees, leaves))
                self.assertIsInstance(seed, int)
                self.assertEqual(objective, table.objective)
                self.assertEqual(meta["objective"], objective)
                self.assertEqual(meta["features"], table.features)
                self.assertEqual(meta["trees"], trees)
                self.assertEqual(meta["requested_leaves"], leaves)
                self.assertEqual(meta["leaves"], leaves - 1)
                evaluation = features_csv(case / "rows.csv")
                calibration = features_csv(case / "calibration.csv")
                self.assertEqual(meta["rows"], len(evaluation))
                train = [r.features for r in training]
                check_partitions(self, train, evaluation, calibration)
                self.assertCountEqual(train + evaluation + calibration, [r[:-1] for r in original])
                for row in training:
                    self.assertIn((*row.features, row.target), original)
                split = (training, evaluation, calibration)
                self.assertEqual(partitions.setdefault(dataset, split), split)
            self.assertCountEqual(shapes, [(name, trees, leaves) for name in expected
                                           for trees, leaves in [(32, 15), (100, 31)]])


class TrainingTests(unittest.TestCase):
    def test_seeded_lightgbm_parameters(self):
        rows = [real.Row((i, i + 0.5), i % 2) for i in range(20)]
        for objective, trees, leaves in [("binary", 32, 15), ("regression", 100, 31)]:
            lgb = MagicMock()
            with self.subTest(objective=objective), patch.dict(
                sys.modules, lightgbm=lgb, numpy=MagicMock()
            ):
                booster = real.train(rows, objective=objective, trees=trees, leaves=leaves, seed=73)
                self.assertIs(booster, lgb.train.return_value)
                lgb.train.assert_called_once()
                call = lgb.train.call_args
                args = dict(zip(("params", "train_set", "num_boost_round"), call.args))
                args.update(call.kwargs)
                self.assertIs(args["train_set"], lgb.Dataset.return_value)
                self.assertEqual(args["num_boost_round"], trees)
                self.assertEqual(args["params"]["objective"], objective)
                self.assertEqual(args["params"]["num_leaves"], leaves)
                self.assertEqual(args["params"]["seed"], 73)
