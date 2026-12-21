# Model limitations and intended use

## Reference specification

Heston supplies a fully specified risk-neutral model with constant interest and
dividend rates. Real valuation requires calibrated curves, forwards and volatility
surfaces, quote cleaning, bid-ask uncertainty and calibration stability checks.
Price agreement with a simulator measures conditional approximation error.
It provides no empirical test of Heston's suitability for observed markets.

The reference covers European calls and puts. Early exercise, path dependence,
jumps, stochastic rates, discrete dividends, collateral adjustments and
counterparty risk are outside the contract specification. The Monte Carlo
benchmark has time-discretisation and sampling error. Its confidence intervals
account for the latter only. Numerical integration tolerances require reassessment
for very short expiries and extreme combinations of parameters.

## Approximation limitations

Ridge regression restricts the pricing surface to a polynomial basis. Boosted
trees produce piecewise-constant responses that can cause unstable Greeks.
Neural networks offer differentiability, while the estimation objective still
permits systematic financial errors. The constrained objective uses soft penalties
at sampled inputs. Global no-arbitrage cannot follow from local empirical checks.

Homogeneity, expiry payoff and put-call parity follow from the common pricing
interface. Their observed compliance confirms these implementation choices.
Monotonicity, bounds and strike convexity require separate scrutiny of the
learned price surface. The fitted models share Heston labels and can therefore
share specification bias.

## Statistical and operational limitations

The design samples plausible parameter intervals with deliberate stratification.
It does not estimate a probability distribution of future market states.
Conditional statistics depend on the chosen parameter distribution and group
definitions. Bootstrap intervals are descriptive of these synthetic market
draws. The group-max calibration procedure relies on exchangeability for
formal conformal guarantees, which distribution shift may violate.

Interpretations depend on the background population or the perturbation method.
SHAP attributes prediction differences and integrated gradients explain response
along a baseline path. A similar explanation may occur even when a model
misprices an option. Ensemble disagreement measures variability across a small
set of seeds and cannot quantify common bias by itself.

Fixed positions and deterministic stress grids isolate the effects of valuation
and sensitivity error. Transaction costs, hedge rebalancing, market impact,
liquidity, funding and collateral would alter operational losses. Gross
underlying notional is a chosen scaling convention, and net aggregation can
hide offsetting individual errors.

The experiment's thresholds are illustrative. Production use would require
a validated usage domain, independent model approval, valuation controls,
fallback reference pricing, calibrated input uncertainty, version governance,
ongoing monitoring and periodic reassessment. Reassess pricing, hedging and
stress use individually. Speed improves the case for an approximation only
when its error and risk restrictions remain acceptable.
