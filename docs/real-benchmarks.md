# Real-data benchmarks

`scripts/generate_real_benchmarks.py` is an opt-in generator for LightGBM
cases trained on public UCI tables. It writes to its own directory, separate
from the default grid produced by `scripts/generate_benchmarks.py`, and reuses
that script's case writer so the benchmark harness reads both the same way.

## Sources and attribution

UCI Machine Learning Repository distributes these datasets under
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

| Dataset and creators | Cache filename | Archive member |
| --- | --- | --- |
| [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication), Volker Lohweg | `banknote+authentication.zip` | `data_banknote_authentication.txt` |
| [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality), Paulo Cortez, António Cerdeira, Fernando Almeida, Telmo Matos and José Reis | `wine+quality.zip` | `winequality-red.csv` and `winequality-white.csv` |
| [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant), Pınar Tüfekci and Heysem Kaya | `combined+cycle+power+plant.zip` | `CCPP/Folds5x2_pp.xlsx` |

Keep the archives and generated cases local under `target/`. Supply the original
ZIP files in the cache for offline use. Omit `--offline` to fetch missing files
from `https://archive.ics.uci.edu/static/public/<id>/<filename>`. The generator
uses a 30-second network timeout and a 64 MiB archive limit. It checks
SHA-256 on every read, including cache hits, and caches a download
only after its digest matches. A cached file with the wrong digest is an
error and is never replaced automatically. Check it against its source
before you replace it. Only the named member of each archive is read, in
memory, with a 64 MiB size cap. Nothing is extracted to disk.

The generator writes `manifest.json` last. If training stops early, use a
fresh output directory for the retry. The verified cache can be reused.

## Transformations and outputs

Read the four banknote measurements as features and the last field as a
binary label. Read red and white wine separately, skipping the semicolon
table header and using the 11 measurements to predict quality. Use only the
first power plant worksheet because the other worksheets repeat observations
in different orders. Predict PE from AT, V, AP and RH. Both wine and power
plant use regression. Preserve numerical column order and reject malformed
or nonfinite rows.

Use a seeded split (seed 42) of whole feature tuples so duplicates stay
together even when their labels differ. Evaluation and calibration each get
whole groups up to a fifth of the table, capped at 256 rows, and the rest
trains. Train both sizes on the same training rows for each table, with 32
trees and at most 15 leaves per tree for small cases and 100 trees and at
most 31 leaves per tree for regular cases.

The manifest lists eight case directories, named `<dataset>_<trees>x<leaves>`
with datasets `banknote`, `wine_red`, `wine_white` and `power_plant`. It also
records each source's title, creators, license, URL, filename and SHA-256
digest, per-table partition sizes, the seed and the transformations above.
Each case contains `model.txt`, `case.json`, up to 256 evaluation rows in
`rows.csv` and separate `calibration.csv` rows reserved for future use. Both CSVs contain only features and have no header.

## Native benchmark workflow

Follow the [native setup](../benches/README.md#running-benchmarks) for the
benchmark environment, including the macOS OpenMP instructions if needed.
Add openpyxl for the power plant workbook. From the repository root, with
the cache prefilled, run the following.

```sh
uv pip install --python target/bench-venv/bin/python openpyxl
target/bench-venv/bin/python scripts/generate_real_benchmarks.py \
  --cache target/uci-cache --offline --output target/real-benchmarks

SPINNEY_BENCH_DIR=target/real-benchmarks \
SPINNEY_PYTHON=target/bench-venv/bin/python \
SPINNEY_RUN_ID=real-data cargo bench --bench baselines
```

The generator refuses a nonempty output directory because the harness
discovers every case subdirectory containing `case.json`. Keep the manifest
and Python package versions with the report at `target/real-benchmarks/report-real-data.md`.
Compare baselines within one run and retain the harness correctness checks.

For a paired real and synthetic power plant stream, see
[synthetic benchmarks](synthetic-benchmarks.md).
