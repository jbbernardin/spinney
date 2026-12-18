# Local rotation for power plant rows

With NumPy and SciPy installed, use only training data in a headerless
AT,V,AP,RH,PE CSV. Values must be finite with at most two decimal places.
Each combination of the first four columns must be unique.

```sh
python3 scripts/rotate_power.py --fit fit.csv --output rotated.csv --count 100 --seed 42
```

Each randomly ordered unused anchor takes seven unused neighbors from
its nearest 96 rows (including itself). Distance uses all five standardized
columns with V multiplied by five. A random orthogonal rotation preserves
each group's means and covariance before restoring its V levels, clipping
to fit bounds and rounding to hundredths. These final steps can change
the statistics. Sampling without replacement excludes feature tuples
already in the fit or output. Incomplete groups are skipped, so even a
count below the fit size can fail.

For a paired benchmark, append `--case-from work/cases/power_plant_real
--case-out work/cases/power_plant_rotated`. Use the same training split.
The new case reuses the model and calibration and scores the four
generated features. Keep evaluation data separate. The script refuses an
`--output` path equal to the fit file or inside either case directory.

This experiment produces synthetic modifications of Pınar Tüfekci and
Heysem Kaya's [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
from UCI ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
It offers no privacy guarantee or assurance of equivalent performance.
