# Power plant synthesis

This opt-in prototype requires Python, NumPy and SciPy. Supply a headerless
CSV of finite training rows in AT,V,AP,RH,PE order, with at most two
decimals per value (the CCPP precision) and unique first four columns
taken together. Keep all hold-out data separate. Request between
one and the number of fit rows, inclusive.

```sh
python3 scripts/smooth_power.py --fit fit.csv --count 100 --seed 42 --output synthetic.csv
```

The output uses the same headerless format. Each distinct random anchor
gets up to 12 other neighbors by Euclidean distance over all five
standardized columns, including PE. For each neighbor, multiply its raw
difference from the anchor by an independent standard normal draw. Add
the sum scaled by 0.8 divided by the square root of the neighbor count
to the anchor. Preserve V, clip to fit ranges and round to hundredths.
Feature matches against fit or generated rows trigger bounded retries.
Some inputs cannot yield enough new rows.

The intended dataset is Pınar Tüfekci and Heysem Kaya's
[Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant)
from UCI, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Generated rows are synthetic modifications. This procedure provides no
privacy guarantee or assurance of realism.
