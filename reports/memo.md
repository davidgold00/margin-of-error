# Underwriting with uncertain resale values

**Decision.** Treat valuation range width as a separate acquisition check and require manual review for borderline simulated economics.

LightGBM's median absolute out-of-fold sale-price error was **\$9,413**. The median 90% valuation interval was **\$64,025** wide, despite covering **90.4%** of 292 held-out Ames sales. A point estimate alone hides the spread that matters to a thin-margin acquisition. [Point-model results](phase1_metric_card.json) · [Calibration results](phase2_metric_card.json)

## The downside and the cost

At synthetic purchase prices set at 85% of predicted resale value, the uncertainty-aware policy had **\$21,257** of maximum monthly drawdown versus **\$129,522** under the point-profit policy. The point rule’s deepest drawdown occurred in February 2007. Measuring drawdown only within the 2008 to 2010 downturn gives \$43,581 for the point rule and \$21,257 for the uncertainty-aware policy. In that window, 88.1% of the uncertainty-aware deals were profitable versus 76.6% for the point rule. The scope is one Ames housing cycle, with a **6.1%** decline in median price from peak to trough.

Across all evaluation months, the uncertainty rule screened in **418 deals** and returned **\$4.95M** in simulated profit. The point rule screened in **597 deals** for **\$12.65M**. Buying every modeled offer would have produced **\$31.46M** and zero drawdown on the monthly cumulative series. All three policies also had zero drawdown at 70% acquisition pricing. These scenarios use synthetic purchase offers, assume acceptance, and omit renovation and capital constraints. [Backtest metrics](phase4_metric_card.json) · [Monthly ledger](phase4_backtest_periods.csv)

## Apply the screen to a single deal

The Phase 5 app shows the scenario resale range, simulated profit distribution, and all three checks. By default, approval requires a range no wider than \$60,000, at least 65% of draws above \$15,000 profit, and no more than 20% of draws at a loss. Cases inside the looser referral thresholds go to manual review. Phase 3 renovation estimates adjust the scenario and remain subject to the width check. [Worked examples](../docs/APP_GUIDE.md#worked-examples) · [Methods and limitations](../docs/PROJECT_EXPLAINER.md)
