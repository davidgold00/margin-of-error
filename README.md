# Margin of Error

**How much should a home buyer trust a model when the potential profit is smaller than the valuation error?** Margin of Error turns a sale-price prediction into a fix-and-flip screen. The Streamlit app shows the estimated resale range, the spread of simulated profits, and the exact checks behind an **APPROVE**, **REFER**, or **DECLINE** decision.

On held-out Ames, Iowa sales, the 90% valuation interval covered **264 of 292 homes (90.4%)** and was **\$64,025 wide at the median**. In a separate historical simulation, adding an uncertainty screen at thin-margin purchase prices reduced maximum drawdown from **\$129,522 to \$21,257** while reducing aggregate simulated profit from **\$12.65M to \$4.95M**.

**Research extension: adaptive calibration.** On 989 historical sales from
2009–2010, calibrating by model-predicted price and property age reduced the
worst-group interval miss rate by 10.7% relative, but missed the 25% target.
Overall coverage was 890/989, just below 90%. Median range width increased
1.87%. The global correction and app remain unchanged. [Temporal replay and
reproduction](docs/ADAPTIVE_CALIBRATION.md)

## Try the underwriting app

From a fresh checkout, use Python 3.12 and run the following. The saved models and feature defaults ship with the repository.

```bash
make setup
make app
```

Open [the local app](http://localhost:8501). The default North Ames profile at a **\$125,000** offer passes all three checks. Raise the offer to **\$127,000** to trigger manual review, then to **\$130,000** to fail the profit check. The valuation range stays **\$38,750** wide throughout.

| Offer on the same property | Mean simulated profit | Simulations with a loss | Decision |
| --- | ---: | ---: | --- |
| \$125,000 | \$19,934 | 4.84% | Approve |
| \$127,000 | \$17,749 | 6.95% | Refer |
| \$130,000 | \$14,470 | 11.35% | Decline |

See the [app guide](docs/APP_GUIDE.md) for the full inputs, the profit thresholds, and an example where the width check declines a scenario even though both profit checks pass.

## What the evaluation showed

| Phase | Method and evidence | Result |
| --- | --- | --- |
| 1. Price prediction | LightGBM on log sale prices, evaluated with repeated five-fold cross-validation and translated back to dollars with a retransformation correction. | Median absolute out-of-fold error of **\$9,413**. The 80th percentile was **\$22,193**. [Metric card](reports/phase1_metric_card.json) |
| 2. Valuation uncertainty | Conformalized quantile regression. Fit quantile models on 949 sales, calibrate on 219, and evaluate the base intervals on 292 disjoint sales. | **90.4%** coverage at a **90%** target. The width cap triggered all **164** declines in the modeled deal screen. [Calibration and verdicts](reports/phase2_metric_card.json) |
| 3. Renovation lift | Five-fold double machine learning with LightGBM nuisance models, controlling for measured property characteristics. | Exterior quality was estimated at **\$5,634 per grade** (95% CI **\$2,063 to \$9,204**) versus **\$425** in the comparison regression. Changing uplift assumptions changed **0 of 10** representative verdicts. [Treatment estimates](reports/phase3_causal_effects.csv) |
| 4. Historical stress test | Expanding-window models refit annually on prior years. Compare three acquisition rules over 43 months from 2007 to 2010. | At offers set to **85%** of predicted resale value, the uncertainty screen reduced peak-to-trough drawdown by **84%** versus the point-estimate rule, while screening in fewer deals. [Backtest metrics](reports/phase4_metric_card.json) |
| 5. Interactive underwriting | Saved point and interval models, configured renovation lift, and seeded profit simulation exposed through three decision checks. | A change in offer price can move the same property from approve to refer to decline. [Worked examples](docs/APP_GUIDE.md#worked-examples) |

The Phase 2 coverage test holds out the interval model's test rows. The accompanying deal screen combines those intervals with Phase 1 point estimates from a model refit on the full labeled data. Its verdict counts describe that screen. Phase 4 independently evaluates both models out of time.

### What lower drawdown cost

![Ames thin-margin backtest. The top panel shows cumulative simulated profit for all three rules. The bottom panel shows drawdown from each strategy's prior peak.](reports/figures/04b_three_strategies_pnl.png)

| Policy at 85% of predicted resale | Deals screened in | Total simulated P&L | Max monthly drawdown | Profitable in downturn |
| --- | ---: | ---: | ---: | ---: |
| Buy all | 2,305 | \$31.46M | \$0 | 79.1% |
| Point-estimate profit ≥ \$15,000 | 597 | \$12.65M | \$129,522 | 76.6% |
| Range width ≤ \$60,000 and simulated loss share ≤ 20% | 418 | \$4.95M | \$21,257 | 88.1% |

The point rule’s \$129,522 drawdown occurred in February 2007, before the defined 2008 to 2010 downturn. Within that window, its maximum drawdown was \$43,581 versus \$21,257 for the uncertainty screen. The screen increased the share of profitable downturn deals by **11.5 percentage points** and gave up **\$7.70M** in aggregate simulated profit across all evaluation months. Buy-all had the highest aggregate profit and no drawdown in its monthly cumulative series. The replay assumes every selected offer is accepted, uses recorded sale prices as resale proxies, excludes renovation, and applies no capital or capacity limit. Ames median sale prices fell **6.1%** from peak to trough. At 70% acquisition pricing, all three rules had zero monthly drawdown. [Monthly ledger](reports/phase4_backtest_periods.csv) · [70% pricing chart](reports/figures/04c_conservative_regime_pnl.png)

### Research extension: does local calibration improve reliability?

A separate replay on **989 recorded Ames sales from 2009 to 2010** compared the same quantile models with global and age/predicted-price group corrections. The worst-group miss rate fell from **15.30% to 13.66%** (10.7% fewer misses relative to baseline, below the 25% target). Overall coverage was 890/989 (89.9899%, just below 90%) and median interval width grew 1.87%. The full acceptance test failed. The app still uses the global correction. These years were already used in earlier research; this is a new-endpoint historical replay, not independent confirmation.

[Read the results, protocol and reproduction steps](https://github.com/davidgold00/margin-of-error/blob/72e5f72b40f1da75a67a4b04711807174071c6ff/docs/ADAPTIVE_CALIBRATION.md) · [Research pull request](https://github.com/davidgold00/margin-of-error/pull/1)

## How the app makes a decision

1. **Estimate value.** LightGBM provides a point estimate. Two quantile models and a conformal correction provide a base sale-price interval. Unentered property fields use saved Ames medians and modes.
2. **Model the flip.** Apply the chosen tier's renovation uplift to the point and interval. The default uplift sums selected observational renovation estimates. Draw resale values from a Normal distribution centered at the adjusted point estimate, with standard deviation based on the range width. Draw holding times separately and subtract purchase, renovation, transaction, and carrying costs.
3. **Apply the decision rule.** Approval requires a range no wider than \$60,000, at least 65% of simulated profits above \$15,000, and at most 20% of simulated outcomes at a loss. Referral keeps the same width cap and relaxes the two profit thresholds to 50% and 30%, respectively. Other scenarios are declined.

The observed coverage applies to base sale-price intervals across held-out Ames homes. The renovation adjustment, distribution shape, and cost inputs determine the simulated profit shares. The data contain no observed flip outcomes for validating those shares. See the [methodology explainer](docs/PROJECT_EXPLAINER.md) and [economic assumptions](docs/assumptions.md).

## Reproduce the analysis

Phases 1 to 3 use the 1,460 labeled competition sales. Phase 4 uses the full 2,930-sale De Cock dataset, ordered by sale date. Phase 5 uses the saved Phase 1 and 2 models and recorded renovation assumptions. Get both raw inputs using the [data instructions](data/README.md), then run:

```bash
make setup
make all
```

The pipeline writes the fitted models, [metric cards and row-level outputs](reports/), and [figures](reports/figures/). Adjust the deal assumptions in [economics.yaml](config/economics.yaml) and the model settings in [model.yaml](config/model.yaml). The [decision log](docs/decisions.md) records the design choices.
