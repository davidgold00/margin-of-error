# Presentation outline

| Slide | Message | Evidence |
| --- | --- | --- |
| 1. The decision | A price prediction can be useful while its error is large enough to erase the deal margin. | A \$9,413 median absolute error and \$22,193 at the 80th percentile. [Phase 1 metrics](phase1_metric_card.json) |
| 2. Measure the range | Two quantile models and a held-out conformal calibration step give a sale-price interval. | 264 of 292 held-out sales covered, with a \$64,025 median width. [Calibration figure](figures/02d_calibration.png) |
| 3. Apply the screen | The app evaluates valuation width, simulated profit above \$15,000, and simulated losses. | Change the offer from \$125,000 to \$127,000 and then to \$130,000. [Live demo steps](../docs/APP_GUIDE.md#worked-examples) |
| 4. Price the work | Observational adjustment can change estimated renovation lift materially. Cost and feasibility still matter. | Exterior quality: \$425 in the comparison regression versus \$5,634 after DML adjustment (95% CI \$2,063 to \$9,204). [Treatment table](phase3_causal_effects.csv) |
| 5. Show the trade-off | At thin-margin purchase prices, the uncertainty screen cut drawdown and reduced aggregate simulated P&L versus the point rule. | \$129,522 to \$21,257 in drawdown, \$12.65M to \$4.95M in profit, and 597 to 418 deals. Show the buy-all benchmark alongside both. [Backtest figure](figures/04b_three_strategies_pnl.png) |
| 6. Bound the conclusion | The replay used one market with synthetic acquisition costs and no capital constraint. | The 70% acquisition regime produced zero drawdown under every policy. Phase 5 loss shares depend on scenario assumptions. [Conservative pricing chart](figures/04c_conservative_regime_pnl.png) · [Methods](../docs/PROJECT_EXPLAINER.md) |
