# Margin of Error methodology

The project asks whether a buyer should screen in a property at a given offer when resale value is uncertain. It uses historical Ames sales for three distinct tasks. Cross-validation measures point-estimate error. A disjoint test set measures the coverage of sale-price intervals. A time-ordered replay compares acquisition policies using historical sale prices and synthetic offers. The app turns the fitted models and explicit cost assumptions into a property-level screen.

## 1. Predict sale price and measure dollar error

Phase 1 uses the 1,460 labeled rows from the Ames Kaggle competition. The target is `log1p(SalePrice)`, which limits the influence of very expensive sales on the loss function. The model pipelines encode categoricals and learn missing-value treatments within the training folds. Evaluation uses five neighborhood-stratified folds repeated three times, with nested tuning for models that require it. Duan's smearing correction reduces the downward bias that comes from directly exponentiating log-scale predictions.

| Point model | Mean fold log-RMSE | Mean fold dollar RMSE |
| --- | ---: | ---: |
| Median baseline | 0.400 | \$79,163 |
| Elastic Net | 0.126 | \$29,685 |
| LightGBM | 0.135 | \$28,500 |

The pipeline uses LightGBM downstream. It had the lowest dollar RMSE among the evaluated models. Elastic Net had the lowest log-RMSE and mean absolute dollar error. The median absolute error across LightGBM out-of-fold predictions was \$9,413 and the 80th percentile was \$22,193. Each sale can contribute a prediction per repeat. [Metric card](../reports/phase1_metric_card.json) · [Out-of-fold residuals](../reports/phase1_oof_residuals.csv) · [Dollar-error figure](../reports/figures/01_price_error_vs_home_price.svg)

## 2. Calibrate a sale-price interval

Phase 2 randomly splits the labeled sales into 949 fitting rows, 219 calibration rows, and 292 test rows. Two LightGBM quantile regressors estimate the 5th and 95th percentiles of log sale price. On the calibration set, the conformal score is the larger of `lower − observed` and `observed − upper`. The fitted correction is the score at rank `ceil((n + 1) × (1 − alpha))`. Subtract it from the lower bound and add it to the upper bound before converting to dollars. This gives marginal coverage under exchangeability, averaged over homes like those used for calibration.

For the 90% target, the interval covered 264 of 292 test sales (90.4%). The median width was \$64,025. The project also checks coverage at five other nominal levels. Width varies across profiles, and the 90% target does not give a conditional probability for a specific house or guarantee the same coverage in another market. [Calibration table](../reports/phase2_calibration.csv) · [Coverage figure](../reports/figures/02d_calibration.png)

**Screening illustration.** Phase 2 paired the CQR test intervals with point-model predictions from the Phase 1 model refit on all 1,460 labeled sales. Under the configured synthetic offers, 127 cases were approved, one was referred, and 164 were declined on width. The width cap also rejected all 50 cases with the highest deterministic point-estimate profit. Because the point model saw these labeled rows during its final refit and the acquisition prices were model-derived, the policy results here describe the modeled screen. The 90.4% coverage result comes from the separate CQR test split. [Per-home screen](../reports/phase2_test_underwriting.csv)

## 3. Estimate renovation lift under measured controls

Phase 3 compares controlled ordinary least squares with a partially linear double machine learning estimate for nine mutable features. For each treatment, LightGBM predicts log sale price and the treatment from measured controls in the training folds. The method subtracts those predictions on the held-out fold. OLS regresses the cross-fitted outcome residual on the treatment residual, with HC3 robust standard errors. Multiplying the log-scale coefficient by the median sale price approximates the dollar effect of one quality step or added unit.

| Feature | Controlled OLS | DML estimate | DML 95% interval |
| --- | ---: | ---: | ---: |
| Exterior quality, per grade | \$425 | \$5,634 | \$2,063 to \$9,204 |
| Kitchen quality, per grade | \$4,146 | \$4,450 | \$1,824 to \$7,076 |
| Basement full bath, per unit | \$9,581 | \$8,520 | \$5,717 to \$11,323 |

The estimates depend on adjustment for measured confounders, usable variation in treatment at comparable property profiles, and the chosen partially linear specification. Unmeasured maintenance and contractor quality can still bias the results. The \$5,634 exterior-quality estimate is well below the configured \$25,000 cost for that treatment. When the project substituted DML-based tier uplifts for percentage-based uplifts on 10 homes chosen across the predicted price range, zero verdicts changed. [Treatment table](../reports/phase3_causal_effects.csv) · [Comparison by home](../reports/phase3_underwriting_comparison.csv)

## 4. Replay acquisitions in sale-date order

Phase 4 uses the full De Cock dataset. Of the 2,930 sales from 2006 to 2010, 2,305 were screened across 43 evaluation months from 2007 to 2010. Four annual model generations train on preceding years only. Each generation holds out part of the historical pool to calibrate its interval. Coverage was 90.1% before the defined downturn window and 89.5% during 2008 to 2010. The older metric card field `coverage_collapsed` records any shortfall from nominal coverage. The observed shortfall during the downturn was 0.5 percentage points.

Every policy sees the same offer within a regime. An offer equals 70% or 85% of predicted resale value. The replay scores acquisitions as observed sale price less the synthetic purchase price and estimated transaction and holding costs. It excludes renovation work, financing and capital constraints.

| Policy | Purchase condition |
| --- | --- |
| Buy all | Every synthetic offer is accepted in the model. |
| Point estimate | Point-estimate profit is at least \$15,000. |
| Uncertainty-aware | The range is no wider than \$60,000 and at most 20% of simulated draws lose money. |

The uncertainty-aware replay uses two checks. Phase 5 adds the probability of clearing a profit buffer and a manual-review band. Drawdown is the drop from a prior peak in cumulative monthly profit. It can be zero even when individual deals lose money.

At 85% acquisition pricing, the uncertainty-aware policy cut full-window drawdown by \$108,265 versus the point-estimate policy and reduced aggregate simulated profit by \$7.70M. The point rule’s \$129,522 peak-to-trough loss occurred in February 2007, before the defined downturn. Considering only peaks and troughs within the 2008 to 2010 window, drawdown was \$43,581 for the point rule and \$21,257 for the uncertainty-aware policy. The policies can select different properties. There is no assumption that the 418 uncertainty-aware approvals are a subset of the 597 point approvals. Buy-all returned the highest cumulative P&L and had zero monthly drawdown under the replay assumptions. At 70% pricing, all policies had zero monthly drawdown. [Strategy metrics](../reports/phase4_metric_card.json) · [Monthly ledger](../reports/phase4_backtest_periods.csv)

## 5. Evaluate a property in the app

The app loads saved models and a feature profile. Unentered property fields use medians or modes. Zero basement area and zero garage spaces clear dependent fields. The selected renovation tier applies a fixed dollar shift by default, summing specified DML estimates, or uses a percentage shift when configured. This adjustment is applied to the point and both bounds. Only the base CQR range has observed coverage evidence.

Each of the 10,000 seeded simulations draws resale from a Normal distribution centered on the adjusted point estimate, with standard deviation equal to scenario range width divided by `2 × 1.645`. A separate truncated Normal generates holding time. The simulation subtracts the offer, renovation budget, transaction costs based on the offer, and time-dependent carrying costs. A value draw can extend past the displayed scenario bounds. The resulting loss shares describe the model assumptions. For each profile, the engine compares range width, profit above the buffer, and losses with the configured thresholds. [App examples and thresholds](APP_GUIDE.md) · [Economic configuration](../config/economics.yaml)

## Evidence index

| Phase | Number | Source |
|---|---|---|
| 1 | \$9,413 median absolute error | [Point model](../reports/phase1_metric_card.json) |
| 2 | 90.4% empirical coverage and \$64,025 median width | [Interval results](../reports/phase2_metric_card.json) |
| 3 | \$5,634 per exterior-quality grade and 0 of 10 verdict changes | [Renovation results](../reports/phase3_metric_card.json) |
| 4 | \$129,522 versus \$21,257 peak-to-trough drawdown at 85% acquisition pricing | [Backtest results](../reports/phase4_metric_card.json) |
| 5 | Approve at \$125,000, refer at \$127,000, decline at \$130,000 for the same default property | [Worked examples](APP_GUIDE.md#worked-examples) |

The [assumptions catalog](assumptions.md) describes cost sources and their sensitivity. The [decision log](decisions.md) records the design choices and the [data instructions](../data/README.md) describe the inputs needed for reproduction.
