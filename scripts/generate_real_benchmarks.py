"""Generate opt-in numerical UCI workloads separately from the default grid.

Prerequisites (loaded lazily): lightgbm and numpy, plus openpyxl for the
power plant workbook.

Usage:
  python3 scripts/generate_real_benchmarks.py --cache target/uci-cache \\
    [--offline] [--output target/real-benchmarks]

See docs/real-benchmarks.md for sources, attribution and the workflow.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import math
import os
import random
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

if __package__:
    from . import generate_benchmarks
else:
    import generate_benchmarks

SEED = 42
HELD_OUT_ROWS = 256
SHAPES = ((32, 15), (100, 31))
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
URL = "https://archive.ics.uci.edu/static/public/{id}/{filename}"
LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
POWER_COLUMNS = ("AT", "V", "AP", "RH", "PE")


@dataclass(frozen=True)
class Source:
    """Pinned UCI archive, cached under its original filename."""

    uci_id: int
    filename: str
    sha256: str


@dataclass(frozen=True)
class Dataset:
    """One named numerical table in an archive, with the target last."""

    name: str
    source: Source
    member: str
    objective: str
    features: int


@dataclass(frozen=True)
class Row:
    """One finite feature vector and its numerical target."""

    features: tuple[float, ...]
    target: float


@dataclass
class Split:
    """Three nonempty partitions with no shared feature tuples."""

    train: list[Row]
    evaluation: list[Row]
    calibration: list[Row]


BANKNOTE = Source(
    267,
    "banknote+authentication.zip",
    "1e2acd9a2085fadf3d8145c12d3d22af853320d52294a6590c2eaf75fdc05227",
)
WINE = Source(
    186,
    "wine+quality.zip",
    "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
)
POWER = Source(
    294,
    "combined+cycle+power+plant.zip",
    "cc7b2a4977c0a44e8221c91d9a7e5746b3c68186cff7e5c61c70af6432b98c7a",
)

# Attribution per UCI id: title, creators and dataset page.
CREDITS = {
    267: (
        "Banknote Authentication",
        "Volker Lohweg",
        "https://archive.ics.uci.edu/dataset/267/banknote+authentication",
    ),
    186: (
        "Wine Quality",
        "Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos and José Reis",
        "https://archive.ics.uci.edu/dataset/186/wine+quality",
    ),
    294: (
        "Combined Cycle Power Plant",
        "Pınar Tüfekci and Heysem Kaya",
        "https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant",
    ),
}

TRANSFORMATIONS = (
    "Banknote: four measurements as features, last field as binary label.",
    "Wine: red and white read separately, header skipped, 11 measurements predict quality.",
    "Power plant: first worksheet only, AT, V, AP and RH predict PE.",
    "Rows are split by whole feature tuple so duplicates never cross partitions.",
    "rows.csv and calibration.csv hold features only, without headers.",
)


def datasets() -> tuple[Dataset, ...]:
    """Describe banknote, red wine, white wine and power plant in stable order."""
    return (
        Dataset("banknote", BANKNOTE, "data_banknote_authentication.txt", "binary", 4),
        Dataset("wine_red", WINE, "winequality-red.csv", "regression", 11),
        Dataset("wine_white", WINE, "winequality-white.csv", "regression", 11),
        Dataset("power_plant", POWER, "CCPP/Folds5x2_pp.xlsx", "regression", 4),
    )


def _verify(source: Source, data: bytes, origin: str) -> bytes:
    digest = hashlib.sha256(data).hexdigest()
    if digest != source.sha256:
        raise ValueError(
            f"SHA-256 mismatch for {source.filename} from {origin}: "
            f"expected {source.sha256}, got {digest}"
        )
    return data


def archive_bytes(source: Source, cache: Path, offline: bool) -> bytes:
    """Verify cached or newly fetched bytes before use. Never fetch offline.

    Use urllib.request.urlopen on a cache miss. Raise ValueError on a digest
    mismatch and FileNotFoundError on an offline miss, naming the archive.
    """
    path = cache / source.filename
    if path.is_file():
        if path.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError(f'{path} exceeds {MAX_ARCHIVE_BYTES} bytes')
        return _verify(source, path.read_bytes(), str(path))
    if offline:
        raise FileNotFoundError(
            f"{source.filename} is missing from cache {cache} and --offline is set"
        )
    url = URL.format(id=source.uci_id, filename=source.filename)
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read(MAX_ARCHIVE_BYTES + 1)
    except (OSError, http.client.HTTPException) as error:
        raise RuntimeError(f"cannot download {source.filename}: {error}") from error
    if len(data) > MAX_ARCHIVE_BYTES:
        raise ValueError(f"{source.filename} exceeds {MAX_ARCHIVE_BYTES} bytes")
    _verify(source, data, url)
    cache.mkdir(parents=True, exist_ok=True)
    # Write through a temporary file so an interrupted run never leaves a partial cache entry.
    handle, temporary = tempfile.mkstemp(dir=cache, prefix=".download-")
    with os.fdopen(handle, "wb") as file:
        file.write(data)
    os.replace(temporary, path)
    return data


def _member_bytes(dataset: Dataset, archive: bytes) -> bytes:
    """Read one exactly named member in memory, bounded in size."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        try:
            info = bundle.getinfo(dataset.member)
        except KeyError:
            raise ValueError(
                f"{dataset.source.filename} has no member {dataset.member}"
            ) from None
        if info.file_size > MAX_MEMBER_BYTES:
            raise ValueError(f"{dataset.member} exceeds {MAX_MEMBER_BYTES} bytes")
        with bundle.open(info) as member:
            data = member.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise ValueError(f"{dataset.member} exceeds {MAX_MEMBER_BYTES} bytes")
    return data


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"expected a number, got {value!r}")
    if isinstance(value, (str, int, float)):
        number = float(value)
    else:
        raise ValueError(f"expected a number, got {value!r}")
    if not math.isfinite(number):
        raise ValueError(f"nonfinite value {value!r}")
    return number


def _rows(dataset: Dataset, records: Iterable[tuple[int, Sequence[Any]]]) -> list[Row]:
    rows = []
    for line, values in records:
        where = f"{dataset.member} line {line}"
        if len(values) != dataset.features + 1:
            raise ValueError(
                f"{where}: expected {dataset.features + 1} fields, got {len(values)}"
            )
        try:
            numbers = [_number(value) for value in values]
        except ValueError as error:
            raise ValueError(f"{where}: {error}") from None
        target = numbers[-1]
        if dataset.objective == "binary" and target not in (0.0, 1.0):
            raise ValueError(f"{where}: binary label must be 0 or 1, got {target:g}")
        rows.append(Row(tuple(numbers[:-1]), target))
    if not rows:
        raise ValueError(f"{dataset.member} contains no data rows")
    return rows


def _text_records(dataset: Dataset, data: bytes) -> list[tuple[int, list[str]]]:
    lines = data.decode("utf-8-sig").splitlines()
    separator = "," if dataset.source.uci_id == BANKNOTE.uci_id else ";"
    start = 0
    if separator == ";":
        header = ('"fixed acidity";"volatile acidity";"citric acid";"residual sugar";'
                  '"chlorides";"free sulfur dioxide";"total sulfur dioxide";"density";'
                  '"pH";"sulphates";"alcohol";"quality"')
        if not lines or lines[0] != header:
            raise ValueError(f"{dataset.member}: unexpected wine header")
        start = 1
    return [
        (number, line.split(separator))
        for number, line in enumerate(lines[start:], start + 1)
        if line.strip()
    ]


def _sheet_records(dataset: Dataset, data: bytes) -> list[tuple[int, Sequence[Any]]]:
    try:
        import openpyxl
    except ImportError:
        raise RuntimeError(
            f"openpyxl is required to read {dataset.member}; install it with pip"
        ) from None
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        # The other worksheets repeat the same observations in different orders.
        values = list(book.worksheets[0].iter_rows(values_only=True))
    finally:
        book.close()
    if not values or tuple(values[0]) != POWER_COLUMNS:
        raise ValueError(f"{dataset.member}: first worksheet header is not {POWER_COLUMNS}")
    return [
        (number, row)
        for number, row in enumerate(values[1:], 2)
        if any(value is not None for value in row)
    ]


def read_rows(dataset: Dataset, archive: bytes) -> list[Row]:
    """Read only the named ZIP member in memory. Use the first XLSX sheet.

    Reject missing members, empty tables, malformed rows, nonfinite values
    and invalid binary labels with ValueError. Load openpyxl lazily and
    report its absence with RuntimeError.
    """
    data = _member_bytes(dataset, archive)
    if dataset.member.endswith(".xlsx"):
        return _rows(dataset, _sheet_records(dataset, data))
    return _rows(dataset, _text_records(dataset, data))


def split_rows(rows: Sequence[Row], seed: int) -> Split:
    """Partition all rows by shuffled feature groups, with at most 256 eval rows.

    Raise ValueError if three disjoint nonempty partitions are impossible.
    """
    groups: dict[tuple[float, ...], int] = {}
    for row in rows:
        groups[row.features] = groups.get(row.features, 0) + 1
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)

    # Hold out about a fifth of the rows for each of evaluation and calibration.
    limit = max(1, min(HELD_OUT_ROWS, len(rows) // 5))
    held = [0, 0]
    partition: dict[tuple[float, ...], int] = {}
    for key in keys:
        size = groups[key]
        slot = next((i for i in (0, 1) if held[i] + size <= limit), None)
        if slot is None:
            partition[key] = 2
        else:
            held[slot] += size
            partition[key] = slot

    split = Split(train=[], evaluation=[], calibration=[])
    targets = (split.evaluation, split.calibration, split.train)
    for row in rows:
        targets[partition[row.features]].append(row)
    if not all(targets):
        raise ValueError(
            f"cannot split {len(rows)} rows with {len(keys)} distinct feature "
            "vectors into nonempty train, evaluation and calibration sets"
        )
    return split


def train(rows: Sequence[Row], *, objective: str, trees: int, leaves: int, seed: int) -> Any:
    """Train a seeded LightGBM booster using only training rows and lazy imports."""
    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError as error:
        raise RuntimeError(f"training requires lightgbm and numpy: {error}") from None
    features = np.asarray([row.features for row in rows], dtype=np.float64)
    labels = np.asarray([row.target for row in rows], dtype=np.float64)
    params = {
        "objective": objective,
        "num_leaves": leaves,
        "max_depth": -1,
        "learning_rate": 0.05,
        "verbose": -1,
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
    }
    train_set = lgb.Dataset(features, label=labels, free_raw_data=False)
    return lgb.train(params, train_set, num_boost_round=trees)


def _provenance(source: Source) -> dict[str, Any]:
    title, creators, page = CREDITS[source.uci_id]
    return {
        "title": title,
        "creators": creators,
        "page": page,
        "license": LICENSE,
        "uci_id": source.uci_id,
        "url": URL.format(id=source.uci_id, filename=source.filename),
        "filename": source.filename,
        "sha256": source.sha256,
    }


def generate(output: Path, cache: Path, offline: bool) -> None:
    """Use generate_benchmarks._write_case for 32/15 and 100/31 per dataset.

    Reuse one split per dataset. Add headerless calibration.csv to each case
    and list case directories and source provenance in manifest.json.
    """
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory {output} is not empty; choose a clean one")
    tables = datasets()

    # Verify every archive and table before training anything.
    archives: dict[Source, bytes] = {}
    splits = []
    for table in tables:
        if table.source not in archives:
            archives[table.source] = archive_bytes(table.source, cache, offline)
        splits.append(split_rows(read_rows(table, archives[table.source]), SEED))

    output.mkdir(parents=True, exist_ok=True)
    cases = []
    summaries = []
    for table, split in zip(tables, splits):
        for trees, leaves in SHAPES:
            name = f"{table.name}_{trees}x{leaves}"
            booster = train(
                split.train, objective=table.objective, trees=trees, leaves=leaves, seed=SEED
            )
            generate_benchmarks._write_case(
                output / name,
                booster,
                [row.features for row in split.evaluation],
                dataset=table.name,
                objective=table.objective,
                requested_leaves=leaves,
                features=table.features,
            )
            generate_benchmarks._write_rows_csv(
                output / name / "calibration.csv", [row.features for row in split.calibration]
            )
            cases.append(name)
        summaries.append({
            "name": table.name,
            "uci_id": table.source.uci_id,
            "member": table.member,
            "objective": table.objective,
            "features": table.features,
            "train_rows": len(split.train),
            "evaluation_rows": len(split.evaluation),
            "calibration_rows": len(split.calibration),
        })

    manifest = {
        "cases": cases,
        "seed": SEED,
        "sources": [_provenance(source) for source in archives],
        "datasets": summaries,
        "transformations": list(TRANSFORMATIONS),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Parse required --cache, optional --offline and --output (target/real-benchmarks).

    Return zero on success. Report expected failures to stderr with nonzero
    status. Standard argparse exits are also supported.
    """
    parser = argparse.ArgumentParser(
        description="Generate opt-in LightGBM benchmark cases from pinned UCI datasets."
    )
    parser.add_argument(
        "--cache", type=Path, required=True,
        help="Directory holding the original UCI ZIP archives (downloaded on a miss).",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Never download; fail if an archive is missing from the cache.",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("target/real-benchmarks"),
        help="Clean directory for generated cases (default: target/real-benchmarks).",
    )
    args = parser.parse_args(argv)
    try:
        generate(args.output, args.cache, args.offline)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote real-data cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
