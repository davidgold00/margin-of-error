# Adaptive calibration: temporal replay

## Result: keep the global correction

**Adaptive calibration reduced the worst-group miss rate from 15.30% to
13.66% (10.7% relative reduction), short of the 25% target.** The same 989
recorded sales from 2009–2010 were evaluated under both methods.

| Release criterion | Global | Adaptive | Gate |
| --- | ---: | ---: | --- |
| Worst-group miss rate | 15.30% | 13.66% | Fail (target 25% fewer misses) |
| Overall coverage | 887/989 (89.69%) | 890/989 (89.9899%) | Fail (at least 90%, one additional covered sale required) |
| Median interval width | $63,313 | $64,500 (+1.87%) | Pass (at most +5%) |
| Adequate evaluation groups | 4/4 | 4/4 | Pass (at least 40 sales each) |

### Where the corrections helped and hurt

| Property group | Sales | Global misses | Adaptive misses | Global median width | Adaptive median width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lower price / newer | 147 | 9 | 9 | $45,862 | $44,128 |
| Lower price / older | 366 | 56 | 50 | $57,009 | $59,433 |
| Higher price / newer | 401 | 27 | 33 | $76,710 | $74,764 |
| Higher price / older | 75 | 10 | 7 | $91,541 | $106,800 |

Older homes gained nine covered sales, but higher-price newer homes lost six.
The total was only three additional covered sales, and in 2010 coverage was
slightly worse (301/341 versus 302/341). At the $60,000 width cap, 553 homes
would require further scrutiny, up from 539. None used the sparse-group
fallback in this replay. These are width flags, not full underwriting verdicts.

A paired 2,000-draw month-block bootstrap across 19 observed months estimated
the adaptive-minus-global difference in worst-group miss rate at approximately
-4.60 to -0.56 percentage points (95% percentile interval). The interval for
the overall miss-rate difference was -1.05 to +0.42 points. Small groups and
one market episode limit the interpretation. The gate failed; leave the
production valuation model and decision thresholds unchanged. Do not retune
the thresholds on the same replay and report that as independent validation.

[Full aggregate metrics and generation metadata](../reports/adaptive_calibration.json).

## Decision and test protocol

A buyer should not trust a narrow resale interval simply because the model has
good average coverage. The original Phase 2 random test covered 264/292 sales
(90.4%), but in the small IDOTRR neighborhood only 4/11 were covered; OldTown
separately covered 19/22. These are exploratory, noisy counts, not evidence of
a stable geography-specific effect. The original interval and underwriting
app are unchanged in this experiment.

**Benchmark:** the existing two LightGBM quantile arms, global 90% conformal
correction and 80/20 fit/calibration split on past sales (seed 42), as in Phase 4.
**Challenger:** identical fitted arms and scores, with separate conformal
corrections for four broad groups formed by property age (under 40 years or
40+ years at the decision year) and raw predicted log-price midpoint (below
or at/above the fit-fold median). No realized sale price, held-out outcome,
or neighborhood miss count defines the groups. If a group has fewer than
40 past calibration sales, use the global interval and flag for manual
review rather than asserting group-specific reliability. A correction may
shrink as well as expand local intervals. Both policies sort crossed quantile
arms before scoring and collapse inverted corrected intervals to the midpoint;
record both counts. This is a common interval validity convention.

Evaluate 2009 and 2010 as separate annual generations on the full 2,930-sale
De Cock Ames data. Each generation refits both arms and calibrates exclusively
on sales from earlier calendar years. The four groups are fixed conceptually,
with the model-midpoint cutoff recomputed from the fit fold alone each year.
Training and calibration split seed, group definitions, minimum count, and
gates are fixed before running the replay. The dataset and years were used
previously for Phase 4, so this is a new-endpoint historical replay, not an
untouched independent confirmation set.

**Acceptance test:** at least a 25% relative reduction in the worst-group
miss rate (maximum of the four prespecified groups among groups with at least
40 evaluation observations), overall coverage at least 90%, and median dollar
width no more than 105% of the global comparator. Require all four groups to
have adequate evaluation support; if not, the gate is inconclusive. Report
coverage and width for every group, including fallback predictions; no dropping
difficult cases. Also show how many intervals exceed the existing $60k
underwriting width cap, and monthly-block paired bootstrap intervals for
changes in overall and worst-group miss rates (conditional on these observed
months, not confidence guarantees for new markets).

No acquisition, renovation or flip-profit simulation is evaluated. Coverage
measures whether the recorded sale price is inside the base valuation range,
not whether a renovation or investment is profitable. Conformal marginal
coverage requires exchangeability; temporal drift can violate it. Local
calibration does not guarantee coverage for individuals or neighborhoods.


## Reproduce the replay

The result used Python 3.12, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0,
LightGBM 4.6.0, Pandera 0.37.1, Pydantic 2.14.4 and SciPy 1.18.1.
The archived report records the core installed versions and the CSV hash.
The full project lockfile may use different versions; use the separate
replay requirements below for the saved result.

```sh
python -m venv .venv-calibration
. .venv-calibration/bin/activate
python -m pip install -r requirements-calibration.txt
mkdir -p data/raw/ames
curl -fsSL https://jse.amstat.org/v19n3/decock/AmesHousing.xls -o /tmp/AmesHousing.xls
python - <<'PY'
import pandas as pd
pd.read_excel("/tmp/AmesHousing.xls").to_csv("data/raw/ames/AmesHousing.csv", index=False)
PY
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m margin_of_error.models.adaptive_calibration --out /tmp/adaptive_calibration.json
PYTHONPATH=src python -m pytest -o addopts='' -q tests/test_adaptive_calibration.py tests/test_conformal.py
```

Source Excel SHA-256:
`3a89a00d318d59ea88231a8fd28e0491e59ccb4ec2a306ed3b5aff42793c4361`.
Converted CSV SHA-256:
`c19025a291d77537fcc35b566e447e55da04397652733ae4d2a14ba3b0e2b8b2`.
The public report contains aggregate results only, not raw sale records.
The test suite includes synthetic boundary checks and a target-mutation test
that ensures same-year and later sale prices cannot influence intervals.
