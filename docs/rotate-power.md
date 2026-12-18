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

## Checking the result

The fitting data alone cannot rule out coincidental matches against
withheld rows. Run the synthetic audit on the full output before using
it. Count any collision as a failed split. Keep both outputs separate
and check the exit status before using either. On a case-insensitive file
system, a path alias discovered after export can leave a populated case
directory even though the standalone CSV write was refused.

In eight exploratory 3,810-row trials with split and generation seeds
2027–2030 and 4171–4174, one split (2028) matched a held-out feature tuple
and was rejected. With detector seed 20261217, four splits passed all
six primary and two fit-aware folded AUC screens at 0.55. Only split
4173 put all eight conditional 95% intervals inside [0.45, 0.55]. The
trials share a data source and cannot establish general equivalence.
