# Research design

## 1. Intended use and scope

The candidate models approximate mark-to-model European equity option valuations under
constant rates, continuous dividend yields and risk-neutral Heston dynamics. Potential
uses include repeated scenario valuation and risk calculation. The experiments assess
each use separately because a price approximation may produce unreliable derivatives
even when aggregate valuation error is low.

The data consist of simulated market configurations and contract grids. They isolate
approximation error from calibration and model specification error. A study of empirical
pricing accuracy would require observed option quotes, bid and ask spreads, curves,
dividend forecasts, calibration and a separate historical evaluation.

## 2. Numerical reference

Use Black-Scholes-Merton as an analytical limiting case. Evaluate Heston characteristic
function prices with stable branch handling and controlled quadrature. Compare quadrature
orders and integration cutoffs, check the deterministic variance limit, and independently
simulate the spot and variance processes using correlated shocks and full-truncation Euler
steps. Report Monte Carlo sampling error separately from time discretisation error.

Both calls and puts will use common contract inputs and pricing interfaces. Derive put
prices using parity for the approximations and explicitly identify parity as a structural
property. Independently simulate both payoffs to check the reference.

## 3. Data and estimation

Sample market configurations with scrambled Latin hypercube designs. Within each market
draw generate multiple maturities and relative strikes. Distinct seed streams and
market identifiers separate fitting, model development, uncertainty calibration, holdout,
stress and confirmation samples. Use spot-normalised call values and relative strike to
enforce price homogeneity. Model expiration directly in the pricing interface.

Fit feature transformations using training observations. Use development data for model
selection and stopping, and calibration data for empirical uncertainty intervals. Freeze
model configurations before holdout evaluation. Use independent confirmation draws for
remediation. Record model seeds, hyperparameters, training duration and dataset identifiers.

Compare a polynomial ridge regression, gradient boosted trees, a smooth feedforward
network, a residual network and an ensemble. Use a common set of inputs and train with
a comparable normalised valuation objective. Test a constrained version of the selected
neural specification with financial penalties based on derivatives of the pricing function.

## 4. Validation and acceptance

Evaluate valuation MAE, RMSE, median, signed bias, maximum and tail errors in currency
and spot-normalised units. Resample market identifiers for bootstrap confidence intervals.
Measure conditional error by strike-to-spot ratio, maturity, variance and correlation.
Evaluate on the interior, near sampled parameter boundaries and outside the training domain.

Use controlled contract perturbations to measure bound, monotonicity, convexity, parity,
homogeneity and expiration failures. Report violation frequency and magnitude. Compare
finite-difference estimates across step sizes and use automatic differentiation for smooth
networks. Define Vega as sensitivity to initial volatility (one percentage point), Theta
as calendar time decay and Rho as the change for a one percentage point rise in the rate.
Report Delta and spot-scaled Gamma separately. Examine sensitivities to other Heston
parameters with their own units.

Study feature attribution, SHAP, integrated gradients, local sensitivities and partial
dependence using a fixed training background. Inspect explanation stability across nearby
inputs and estimation seeds.

Use stress grids and combined shocks in volatility, correlation, spot, rates, maturity
and other Heston parameters. Check float precision, seed stability and input noise.
Calibrate ensemble intervals on a dedicated calibration sample and assess error coverage,
width and uncertainty/error rank association under holdout and stress conditions.

Use fixed hypothetical long and short positions and contract multipliers. Compare
aggregate valuation, Greeks, stressed P&L and the residual errors after a static delta
hedge. No allocation or position selection occurs in these experiments.

The acceptance limits in the YAML file are hypothetical research tolerances, expressed
relative to spot or gross notional to permit comparisons across contracts. For a spot of
100, a mean normalised price error of 0.0025 corresponds to 0.25 currency units. The
tail and bias thresholds guard against occasional large errors and persistent misvaluation.
The Greek tolerances limit risk sensitivity error in the units above. Stress tolerances
allow greater error under extreme inputs and require clear escalation when breached.
Calibrated intervals target 90% simultaneous market-group coverage. Empirical
coverage below 85% at the contract or market-group level flags undercoverage.
An absolute net valuation discrepancy above 0.5% of initial gross underlying
notional triggers a materiality finding.
These limits are research assumptions and require desk-specific justification for operational use.

## 5. Implementation sequence

| Stage | Planned work and verification |
|---|---|
| 1 | Package configuration and research protocol |
| 2 | Contract and market definitions, Black-Scholes-Merton, Heston quadrature and numerical tests |
| 3 | Monte Carlo verification, grouped sampling, data quality and frozen model specifications |
| 4 | Neural, residual, ridge, boosted and ensemble estimators with fitting tests |
| 5 | Independent valuation accuracy, conditional error and financial consistency |
| 6 | Numerical Greeks, automatic differentiation and static hedge validation |
| 7 | Explainability, input perturbations, precision and market stress |
| 8 | Uncertainty calibration, financial materiality and risk register |
| 9 | Constrained estimation, fresh confirmation, computational comparisons and CI |
| 10 | Full experiment run, tables, figures, notebooks and formal report |

Package modules will follow financial responsibilities in a shallow structure. Separate
data and model artifacts from tracked numerical summaries. Add tests alongside functional
changes and execute them before each commit.

## 6. Initial references

- Heston (1993), [A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options](https://doi.org/10.1093/rfs/6.2.327).
- Liu, Oosterlee and Bohte (2019), [Pricing Options and Computing Implied Volatilities using Neural Networks](https://repository.tudelft.nl/record/uuid%3A1207904a-5f35-44e6-83d5-2c72071fdc8d).
- Sundararajan, Taly and Yan (2017), [Axiomatic Attribution for Deep Networks](https://proceedings.mlr.press/v70/sundararajan17a.html).
- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://papers.nips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
- Federal Reserve, [Supervisory Guidance on Model Risk Management](https://www.federalreserve.gov/frrs/guidance/supervisory-guidance-on-model-risk-management.htm).
