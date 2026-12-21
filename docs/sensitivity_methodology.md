# Financial sensitivity and hedge validation

## 1. Units and estimators

Let $V$ denote the currency price of one option. Each partial derivative
holds the other physical contract and market parameters fixed. The project
uses these sensitivities.

| Greek | Definition and units |
|---|---|
| Delta | $\partial V/\partial S$, currency change per unit of spot |
| Gamma | $\partial^2 V/\partial S^2$, curvature per squared unit of spot |
| Vega | $0.01\,\partial V/\partial\sigma_0$, where $\sigma_0=\sqrt{v_0}$ |
| Theta | $-(\partial V/\partial T)/365$, calendar-day time decay |
| Rho | $0.01\,\partial V/\partial r$, value change per percentage point of interest rate |
| Dividend rho | $0.01\,\partial V/\partial q$ |
| Long-run vega | $0.01\,\partial V/\partial\sqrt{\theta}$ |
| Mean reversion, vol of variance and correlation | Derivatives per unit of their respective Heston parameters |

For independent finite differences, at physical parameter $x$ with perturbation $h$,

$$
V_x\approx\frac{V(x+h)-V(x-h)}{2h},
\qquad V_{SS}\approx\frac{V(S+h)-2V(S)+V(S-h)}{h^2}.
$$

Use second-order one-sided first differences near admissible parameter boundaries.
For Vega, bump volatility before squaring to obtain the variance input. Use the
refined Heston integration rule for the reference and compare half and double
the nominal difference step. Black-Scholes analytical Greeks verify the difference
implementation separately.

For smooth networks, automatic differentiation acts on the physical monetary price.
It accounts for the change in $K/S$ when spot changes while strike stays fixed.
Compute second derivatives by differentiating Delta. Evaluate fitted neural weights
with float64 arithmetic and compare the resulting derivatives with both native
float32 and promoted float64 finite differences. For the ensemble, average member
Greeks. The ridge and tree models use finite differences, with step-size stability
reported separately.

Sensitivity errors enter the acceptance criteria in comparable units. Delta needs
no rescaling, Gamma is multiplied by spot, and other currency sensitivities
are divided by spot. The report retains original monetary units as well. The
acceptance thresholds for Delta, scaled Gamma and normalised Vega follow the
frozen validation criteria.

## 2. Sampling and diagnostic interpretation

The sensitivity study selects two contracts per holdout market using a fixed seed.
The same sample serves every model and option type. Report MAE, RMSE, bias, tail
and maximum errors, together with Spearman rank correlations between absolute
normalised price errors and absolute sensitivity errors.

Differentiation amplifies both local approximation error and finite precision.
For piecewise-constant tree surfaces a finite-difference result can depend strongly
on bump width. Neural estimates can be smooth while still responding incorrectly
to underlying financial variables. Step-size diagnostics separate numerical
differentiation effects from errors in the learned valuation surface.

## 3. Controlled delta hedge

For a long European option, compare a static reference-delta hedge with a hedge
using the candidate Delta. Both portfolios use reference option values for
scenario repricing. For an instantaneous spot shock $\Delta S$,

$$
P^{ref}=V_H(S+\Delta S)-V_H(S)-\Delta_H\Delta S,
\qquad
P^{model}=V_H(S+\Delta S)-V_H(S)-\Delta_M\Delta S.
$$

Here $V_H$ denotes the Heston reference and $\Delta_H$ and $\Delta_M$
are the reference and candidate hedge ratios at the initial market. The
incremental P&L attributable to the sensitivity error is

$$
P^{model}-P^{ref}=(\Delta_H-\Delta_M)\Delta S.
$$

Incremental loss is the negative of incremental P&L. The reported tail
loss uses its empirical 95th percentile and the mean of losses at or above
that percentile. The experiment holds maturity and all other Heston parameters
fixed. A common
grid contains positive and negative shocks of 2%, 5%, 10% and 15%. The loss tail
summaries describe this equally weighted scenario grid per option. They do not
estimate a probability distribution for realised trading losses. The difference
isolates the financial effect of a wrong hedge ratio, while the reference hedge
still incurs nonlinear option exposure.

Run after model estimation:

```bash
python -m research.validate_sensitivities
```

The outputs contain per-contract Greeks, error metrics, differentiation convergence,
acceptance decisions and hedge scenarios under `outputs/sensitivities/`.

## 4. Initial sensitivity and hedging findings

The demo evaluates 256 contracts from the 128 holdout market groups.

| Candidate | Delta MAE | Spot-scaled Gamma MAE | Vega MAE / spot |
|---|---:|---:|---:|
| Ridge | 0.081531 | 0.576611 | 0.000339 |
| Gradient boosted | 0.423363 | 329.177649 | 0.001217 |
| Feedforward | 0.026218 | 0.213772 | 0.000222 |
| Ensemble | 0.025273 | 0.227748 | 0.000194 |
| Residual | 0.017782 | 0.159769 | 0.000187 |

All neural candidates satisfy the Delta and Vega tolerances. Every candidate
exceeds the spot-scaled Gamma MAE limit of 0.10. The tree estimate of Gamma
changes substantially with the spot perturbation, reflecting discontinuities
in its fitted pricing surface. For the Heston reference, the largest mean
spot-scaled Gamma difference under the step-size variations is approximately
2.92e-5.

At the nominal spot step, the residual network's float32 finite-difference
Gamma differs from its automatic-differentiation estimate by a mean of
0.007358 in validation units. The float64 difference falls to approximately
0.000006. The reference discrepancy of 0.159769 therefore substantially
exceeds the observed arithmetic effects. Residual price error and Delta error
have a Spearman correlation of 0.275 in absolute terms, an imperfect
relationship for identifying sensitivity failures from price errors alone.

The instantaneous hedge experiment evaluates 2,048 shock-contract
combinations per candidate and option type. The 95th percentile of
additional adverse loss per long option is approximately 0.418 currency
units for the residual model, 0.580 for the feedforward network and
9.587 for gradient boosting. The residual estimate reduces the hedge
error in this experiment, although the Gamma criterion remains breached.
