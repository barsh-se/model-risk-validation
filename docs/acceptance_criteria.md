# Model acceptance criteria

The research criteria in `configs/validation_criteria.yaml` are fixed for the
hypothetical pricing application. They express errors relative to spot or gross
notional rather than depending on one arbitrary contract size.

The initial valuation assessment tests mean absolute normalised error against
0.0025, its 95th percentile against 0.01 and absolute mean signed error against
0.001. Each option type is assessed separately. Bias and tail thresholds address
systematic misvaluation and concentrated errors.

The financial consistency assessment applies a normalised material violation
threshold of 0.0001 and a maximum material violation frequency of 1% to each
restriction. The numerical violation rate uses a smaller tolerance and remains
visible even when the material criterion passes.

Later stages apply the predefined sensitivity, stress, coverage and aggregate
materiality limits. Model decisions must reflect the intended use, uncertainty
around the estimated errors and the severity of individual failures. An acceptance
table retains each breached criterion for inclusion in the risk register.

These are illustrative tolerances for the controlled experiment. Operational limits
depend on contract sizes, collateral, market liquidity, hedging frequency, valuation
adjustments and the use of the model.
