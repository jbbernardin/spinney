# Real-data benchmarks

This opt-in generator is specified here for the implementation stage.
The current skeleton cannot generate cases yet.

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
must check SHA-256 on every read, including cache hits. If a digest differs,
check the file against its source before replacing it.

## Transformations and outputs

Read the four banknote measurements as features and the last field as a
binary label. Read red and white wine separately, skipping the semicolon
table header and using the 11 measurements to predict quality. Use only the
first power plant worksheet because the other worksheets repeat observations
in different orders. Predict PE from AT, V, AP and RH. Both wine and power
plant use regression. Preserve numerical column order and reject malformed
or nonfinite rows.

Use a seeded split of whole feature tuples so duplicates stay together
even when their labels differ. Train both sizes on the same training rows
for each table, with 32 trees and at most 15 leaves per tree for small
cases and 100 trees and at most 31 leaves per tree for regular cases.

The manifest lists eight case directories and records source filenames and
SHA-256 digests. Each case contains `model.txt`, `case.json`, up to 256
evaluation rows in `rows.csv` and separate `calibration.csv` rows reserved
for future use. Both CSVs contain only features and have no header.

## Native benchmark workflow

Follow the [native setup](../benches/README.md#running-benchmarks) for the
benchmark environment, including the macOS OpenMP instructions if needed.
Add openpyxl for the power plant workbook. From the repository root, with
the cache prefilled, run the following after implementation.

```sh
uv pip install --python target/bench-venv/bin/python openpyxl
target/bench-venv/bin/python scripts/generate_real_benchmarks.py \
  --cache target/uci-cache --offline --output target/real-benchmarks

SPINNEY_BENCH_DIR=target/real-benchmarks \
SPINNEY_PYTHON=target/bench-venv/bin/python \
SPINNEY_RUN_ID=real-data cargo bench --bench baselines
```

Use a clean output directory because the harness discovers every case
subdirectory containing `case.json`. Keep the manifest and Python package
versions with the report at `target/real-benchmarks/report-real-data.md`.
Compare baselines within one run and retain the harness correctness checks.
