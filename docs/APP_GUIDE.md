# Phase 5 Underwriting App

[Project overview](../README.md) · [Methods and evidence](PROJECT_EXPLAINER.md) · [Economic assumptions](assumptions.md)

The app screens a single fix-and-flip scenario using models trained on Ames, Iowa sales from 2006 to 2010. The verdict is a screening decision. The panel below it shows the threshold, the scenario result, and the status for each check.

## Launch

Use Python 3.12. From the repository root, run:

```bash
make setup
make app
```

Open [http://localhost:8501](http://localhost:8501). The app loads the fitted point and interval models and a saved feature profile directly from `models/`. For a fresh build of those artifacts, obtain the labeled competition data in the [data instructions](../data/README.md) and run `make train uncertainty app-artifacts`.

## Worked examples

Start with the default property and **Minimal** renovation. The property is a constructed Ames profile with 1,464 sq ft of living area, quality 6 of 10, construction year 1973, two full baths, zero half baths, typical kitchen quality, 991 sq ft of basement, and a two-car unfinished garage in North Ames (`NAmes`).

Change **Purchase price ($)** to reproduce the first three rows. For the last row, set the offer to \$110,000, living area to 3,500 sq ft, and overall quality to 9. Leave the other inputs at their defaults.

| Scenario | Range width | Draws above \$15,000 profit | Draws below \$0 | Mean profit | Screen |
| --- | ---: | ---: | ---: | ---: | --- |
| Default home, \$125,000 offer | \$38,750 | 66.42% | 4.84% | \$19,934 | **Approve**. All checks pass. |
| Default home, \$127,000 offer | \$38,750 | 59.37% | 6.95% | \$17,749 | **Refer**. Only the profit check is borderline. |
| Default home, \$130,000 offer | \$38,750 | 48.12% | 11.35% | \$14,470 | **Decline**. Too few draws clear \$15,000. |
| Larger, higher-grade profile, \$110,000 offer | \$244,779 | 98.39% | 1.00% | \$175,907 | **Decline**. The valuation range exceeds the cap. |

For the default home, the base estimate is **\$157,894**, with a **\$138,577 to \$177,326** base interval. The minimal tier applies **\$6,771** of assumed lift and an **\$8,000** renovation budget. The scenario point estimate is **\$164,665**, and the shifted range is **\$145,347 to \$184,097**. Holding the property and renovation plan fixed keeps the value range fixed as the offer changes.

## Decision checks

| Check | Approve | Refer |
| --- | ---: | ---: |
| Width of the scenario resale range | ≤ \$60,000 | ≤ \$60,000 |
| Share of simulations with profit above \$15,000 | ≥ 65% | ≥ 50% |
| Share of simulations with a loss | ≤ 20% | ≤ 30% |

Approval requires meeting all three strict thresholds. Referral requires meeting all three referral thresholds with at least one approval threshold missed. Any result outside the referral thresholds is declined.

## What the outputs mean

**Resale valuation.** LightGBM predicts log sale price, then applies a retransformation correction. Conformalized quantile regression estimates a base sale-price interval using two quantile models calibrated on a separate set of sales. The nominal 90% base intervals covered 264 of 292 held-out homes. The app applies the selected tier's assumed lift to the point and both bounds. That scenario range has no separate post-renovation coverage test.

**Simulated profit.** The app draws resale values from a Normal distribution centered at the adjusted point estimate. Its standard deviation is the scenario interval width divided by `2 × 1.645`, so draws can extend past the displayed bounds. Holding periods follow a truncated Normal centered at four months and bounded to one to twelve months. By default the app draws 10,000 scenarios with a fixed seed. Each draw deducts the offer, renovation budget, 6% of the offer for transaction costs, and 0.8% of the offer per holding month for carrying costs. The 10th and 90th percentiles summarize the spread. The shares represent these model inputs and assumptions.

**Renovation estimates.** Each row compares one unit or quality step's adjusted average uplift from Phase 3 with a configured cost. The input grade or count comes from the supplied or imputed profile. The table flags top grades and absent features where applicable. Tier uplifts use predefined bundles of average estimates. Their effect on an individual property is uncertain and depends on scope and feasibility.

## Change assumptions

The **How this deal was evaluated** panel shows the current base interval, uplift, budget, and simulation formula. The **Economic configuration** panel displays the loaded values. To change costs, holding times, or thresholds, edit [config/economics.yaml](../config/economics.yaml) and restart the app. To regenerate historical reports with changed assumptions, run the corresponding phases from the [reproduction instructions](../README.md#reproduce-the-analysis).
