# Constrained estimation and independent confirmation

## 1. Remediation objective

The residual model has the smallest initial holdout valuation and Gamma errors
among the baseline candidates, but both remain above the predefined limits.
It also produces negative option values and material lower-bound and
monotonicity violations. Use the fitted residual state as the starting point
for two matched continuation experiments.

Let $m=K/S$ and $f=C/S$. Subscripts of $f$ denote partial derivatives
with the other normalised inputs held constant. The dimensionless call bounds are

$$
\max(e^{-qT}-me^{-rT},0)\le f\le e^{-qT}.
$$

The monetary call Delta, spot-scaled Gamma and normalised Vega follow by
the chain rule:

$$
\Delta=f-mf_m,\quad S\Gamma=m^2 f_{mm},
\quad \frac{\mathrm{Vega}}{S}=0.02\sqrt{v_0}\,f_{v_0}.
$$

The monotonicity penalty enforces the call Delta interval
$[0,e^{-qT}]$ and relative strike slope interval $[-e^{-rT},0]$.
These inequalities also protect the corresponding parity-derived put
monotonicity. Penalise negative spot-scaled Gamma to encourage strike
convexity. Square each positive distance from the financial restriction.

The estimation loss is

$$
\mathcal L=\mathcal L_{\mathrm{valuation}}+
2\mathcal L_{\mathrm{bounds}}+
0.1\mathcal L_{\mathrm{monotonicity}}+
0.05\mathcal L_{\mathrm{convexity}}+
0.05\mathcal L_{\mathrm{sensitivities}}.
$$

The sensitivity term combines squared errors in Delta, scaled Gamma and
normalised Vega using respective internal weights 1, 0.01 and 100 to
balance their different numerical scales. Select at most one derivative
supervision contract from each training market and compute finite-difference
reference Greeks. Use a separate development derivative sample to assess
the objective. The weights and supervision budget are declared in the
configuration before confirmation.

## 2. Matched comparison

Continue estimation for sixty epochs using the original residual weights,
a quarter of the initial learning rate, common minibatch order and matching
training data. The unconstrained continuation uses the same price objective
with zero financial penalty weights. The constrained continuation uses
the augmented objective. Select each candidate state by its estimation
objective on the development data. This provides a comparison against
additional training as well as the original residual model.

The penalties are soft. The confirmation study measures remaining
financial violations. Additional parameter fitting remains confined to
training and model development data.

## 3. Confirmation and computation

Persist both revised models and a manifest before scoring the separate
confirmation partition. Evaluate the original residual model and both
continuations using the original valuation and sensitivity thresholds,
fresh stress configurations and a new fixed hypothetical book. Recalibrate
constant-width grouped error intervals independently for each candidate
using the dedicated calibration partition and compare coverage and width.

Measure warmed CPU pricing latency in batches of 1, 128 and 1,024 contracts,
using the median of five timed calls. The reference uses fixed Heston
quadrature. Timing includes the common DataFrame pricing interface.
Results depend on hardware, thread allocation and batch size and therefore
describe the local experiment.

The confirmation decision table counts individual criteria by application.
Update findings concerning the original residual model according to whether
the constrained candidate meets or reduces the corresponding failures on
confirmation data.

```bash
python -m research.validate_remediation
```

The outputs include training history, independent confirmation metrics,
timing data and updated model risk findings under `outputs/remediation/`.

## 4. Independent confirmation findings

The three candidates were assessed on 1,024 confirmation contracts from
128 previously unused market configurations. The two continuations
use 512 training derivative targets and 96 development derivative targets.

| Model | Normalised MAE | Lower-bound violation frequency (calls) | Delta MAE | Scaled Gamma MAE |
|---|---:|---:|---:|---:|
| Original residual | 0.002535 | 5.76% | 0.017613 | 0.165736 |
| Matched price-only continuation | 0.002098 | 5.37% | 0.014845 | 0.157347 |
| Constrained continuation | 0.002320 | 3.32% | 0.011440 | 0.124263 |

Both continuations meet the predefined mean pricing error criterion.
The price-only continuation achieves the lowest MAE. The financially
constrained objective reduces the frequency of call non-negativity
violations from 2.83% to 0.98%, spot monotonicity failures from 1.46%
to 0.78% and strike monotonicity failures from 1.56% to 0.88%.
Lower-bound violations remain above the 1% tolerance. The constrained
Gamma MAE exceeds the limit of 0.10 despite improving substantially.

| Model | Failed financial consistency criteria | Failed stress criteria | Failed uncertainty criteria |
|---|---:|---:|---:|
| Original residual | 8/18 | 6/28 | 9/15 |
| Matched price-only continuation | 7/18 | 6/28 | 10/15 |
| Constrained continuation | 5/18 | 8/28 | 9/15 |

The constrained model reduces the combined-shock p95 normalised
valuation error from 0.042560 to 0.031370, above the stress limit of
0.025. Its broader stress acceptance count declines. The additional
adverse delta-hedging loss p95 decreases from 0.420835 to 0.276667
currency units per option on the confirmation shock grid.

On confirmation, the constant-width grouped intervals for the original,
price-only and constrained candidates cover 94.53%, 93.75% and 96.88%
of complete market groups. Their mean normalised widths are 0.024428,
0.019975 and 0.020522. The constrained model's worst absolute fixed-book
scenario P&L error is approximately 25,835 currency units, compared with
27,735 for the original and 17,770 for the price-only continuation.

The local timing experiment measures approximately 187.68 microseconds
per contract for Heston and 1.44 microseconds for the constrained network
at batch size 1,024. The original and revised residual architectures
share the same inference structure. These timings provide evidence of
batched computational efficiency on the tested hardware.

The confirmation register marks the original residual valuation finding as
remediated because the constrained continuation passes all six valuation
criteria. The original residual still fails two of those criteria on
confirmation. Financial consistency is partially mitigated, while sensitivity
and stress findings remain open. The constrained model remains unsuitable for
unrestricted valuation and risk calculation under the predefined criteria.
