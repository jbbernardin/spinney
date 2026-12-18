# Profile-guided builds for a fixed model

`scripts/profile_static.py` is an optional offline tool. It turns one model
into a `spinney_fixed` rlib built with profile-guided optimization (PGO). The
library exposes the same API as the `static_trees` example output:

```rust
pub fn predict_raw(row: &[f64]) -> Option<f64>;
pub fn predict(row: &[f64]) -> Option<f64>;
```

Pass `--pool all`, `--pool leaves` or `--pool thresholds` to share constants
by bit pattern during generation. The plain, training and final builds all
use that same source. Omitting the flag preserves the default generator.
Pooling can reduce instruction size or add memory traffic.
Measure the result on your own model and rows.

## Offline toolchain and case files

The tool needs Python 3 (stdlib only), stable `rustc`, `cargo` for this
checkout and an `llvm-profdata` built from the same LLVM as `rustc`. The
matching one ships with rustup:

```sh
rustup component add llvm-tools-preview
```

By default the tool looks for it in
`$(rustc --print sysroot)/lib/rustlib/<host>/bin/`. Pass `--llvm-profdata PATH`
to use another binary. The path is resolved against the current directory and
run as that absolute path, never looked up on `PATH`, so pass a full or
relative path rather than a bare command name. A mismatched LLVM version
usually makes the merge or the final build fail.

The tool runs `cargo run --offline`, so it never touches the network. Fetch the
checkout's dependencies once beforehand:

```sh
cargo fetch
```

A case directory holds three files:

- `model.txt`: a LightGBM text model that `spinney::Model` accepts.
- `rows.csv`: held-out evaluation rows, used only for verification.
- `calibration.csv`: training rows for the profile.

Both CSV files have no header and one row per line, with exactly one decimal
value per model feature. Values must be finite.

```sh
python3 scripts/profile_static.py --case path/to/case \
    --output out/libspinney_fixed.rlib
```

Missing parent directories of `--output` are created when the library is
published. The output may not be one of the case input files.

The tool runs only `cargo`, `rustc` and `llvm-profdata` from your toolchain,
plus a small driver whose source is fixed in the script. The model reaches the
trusted `static_trees` generator by path. Rows are passed to the driver on
stdin as `f64` bit patterns and are never formatted into source code. Nothing
in the case directory is executed.

## Calibration and held-out evaluation

Calibration rows should look like production traffic, since the profile records
which branches they take. Good sources are a recent sample of logged requests or
a split of the validation set. Keep them disjoint from `rows.csv` so the
verification step measures rows the profile never saw. Repeated rows are
allowed and weight the profile.

For a headerless pool of numeric rows, split by feature vector to avoid overlap.

```python
import csv, random

with open("pool.csv", newline="") as pool:
    rows = [tuple(map(float, r)) for r in csv.reader(pool)]
unique = list(dict.fromkeys(rows))  # -0.0 and 0.0 count as the same vector
random.Random(0).shuffle(unique)
if len(unique) < 2:
    raise ValueError("need at least two distinct feature vectors")
held_out = set(unique[: max(1, len(unique) // 5)])
evaluation = [r for r in unique if r in held_out]
calibration = [r for r in rows if r not in held_out]
for name, part in [("rows.csv", evaluation), ("calibration.csv", calibration)]:
    with open(name, "w", newline="") as f:
        csv.writer(f).writerows(part)
```

The tool rejects empty files, malformed or non-finite values, wrong widths and
any vector that appears in both files, comparing by value so `-0.0` matches
`0.0`.

## Linking libspinney_fixed.rlib

The rlib has no dependencies. Link it with `--extern`:

```rust
// main.rs
fn main() {
    let row = [0.5, 1.25];
    println!("{:?}", spinney_fixed::predict(&row));
}
```

```sh
rustc --edition=2024 -O main.rs --extern spinney_fixed=out/libspinney_fixed.rlib
```

An rlib is tied to the exact `rustc` that built it, so build the consumer with
the same compiler. Without PGO, including the generated source as a module
is simpler.

## Verification and tradeoffs

The tool builds the generated source three times in a private temporary
directory, each as `--crate-type rlib --edition=2024 -O -Ccodegen-units=1`:

1. Unprofiled, then scores `rows.csv` to get reference raw bits.
2. With `-Cprofile-generate`, then runs `calibration.csv` through a driver
   linked with the profiling runtime. `llvm-profdata merge` combines the result.
3. With `-Cprofile-use`, then scores `rows.csv` again.

The output is replaced atomically only if every raw score from step 3 has the
same bits as step 1. On any failure an existing output file is left unchanged.
The published file keeps the permissions `rustc` gave the built library.

Tradeoffs:

- Build cost is three compiles of the generated code, which already grows with
  the total leaf count.
- The rlib embeds one model. Any model change needs a full rerun.
- The profile reflects the calibration distribution. If traffic drifts, the
  layout may favor the wrong branches; rerun with fresh calibration rows.
- Predictions do not depend on the profile. Only code layout and branch
  ordering change, and the bit check confirms this on the held-out rows.
