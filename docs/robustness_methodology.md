# Explainability and robustness

## 1. Economic interpretation

The explanation study uses spot-normalised call prices and nine input
features. Select twelve holdout contracts from distinct market groups and
six training contracts from distinct groups as the background distribution.
The exact interventional SHAP calculation enumerates all 512 feature coalitions.
For feature $j$, with $N$ the full set of features and $\lvert N\rvert=9$,

$$
\phi_j=\sum_{A\subseteq N\setminus\{j\}}
\frac{|A|!(|N|-|A|-1)!}{|N|!}
\left[v(A\cup\{j\})-v(A)\right].
$$

Here $v(A)$ is the mean candidate prediction with features in $A$ fixed at the
explained observation and the remaining features sampled from the fixed
background. Compute the same contributions with refined Heston prices.
The difference measures attribution fidelity against the reference under
one common intervention rule. Marginal interventions can create combinations
with unusual financial dependence. The resulting attribution depends on
the selected background and does not imply a causal relationship.

For neural models, integrated gradients use a straight path from the mean
background to the explained point. For normalised price function $f$, explained
input $x$ and baseline $x'$,

$$
IG_j=(x_j-x'_j)\int_0^1
\partial_j f(x'+a(x-x'))\,da.
$$

A Gauss-Legendre rule integrates the derivatives. Record completeness error
relative to the prediction change. Compare local slopes calculated by
financial feature perturbations against Heston, and compare partial dependence
curves on a common training background. These provide separate economic
response checks with interpretable units.

A deterministic nearby-input perturbation measures how attribution vectors
change. The experiment also records attribution dispersion across network
estimation seeds. A stable explanation alone supplies no guarantee of valuation
accuracy.

## 2. Domain and market stress

A separate seed generates 64 markets and four contracts per market. Each
scenario applies explicit changes in spot, initial or long-run variance, rate,
correlation, maturity, relative strike or other stochastic volatility
parameters. Spot shocks hold the absolute strike constant. The combined
scenario shocks several market parameters simultaneously.

Classify the resulting inputs by the declared training ranges. Any parameter
outside its interval implies extrapolation. Within the declared ranges,
an input within 5% of the interval width from either endpoint on at least
one dimension belongs to the boundary region. Remaining
inputs belong to the interpolation region. The stress sample includes
fresh configurations drawn within the training domain.

Reference values use a 1,024-node and a 2,048-node integration rule. Report
the difference relative to spot and escalate discrepant or financially
inconsistent reference prices to adaptive integration. A failed reference
quality criterion stops the run for review.

For each candidate, calculate errors and no-arbitrage violations by scenario.
Record the stress p95 criterion separately by domain. The input measurement
error experiment perturbs observed inputs while retaining true reference
values. Reference repricing at the corrupted inputs isolates the response
that arises from input error itself.

The precision assessment compares predictions after float32 input rounding
and, for neural models, after promoting their fitted weights to float64.
Report seed-specific valuation errors and ensemble disagreement separately.
These checks examine numerical and estimation sensitivity without changing the
frozen candidate specifications.

Run the combined stage:

```bash
python -m research.validate_robustness
```

The output contains explanation attributions, completeness and stability checks,
local responses, partial dependence curves, stressed valuation metrics and
financial consistency, reference quality and precision evidence.

## 3. Initial experimental findings

The following table counts the scenarios meeting the predefined 0.025
normalised p95 absolute-error limit for calls and reports the combined
equity-volatility shock separately.

| Candidate | Scenarios meeting limit (14 total) | Combined shock p95 error |
|---|---:|---:|
| Ridge | 0 | 0.265848 |
| Gradient boosted | 4 | 0.059680 |
| Feedforward | 7 | 0.049605 |
| Ensemble | 8 | 0.033211 |
| Residual | 10 | 0.042718 |

The residual network passes the largest number of individual scenario
criteria. Every model exceeds the permissible tail error in the combined
shock. The ensemble has the lowest combined-shock tail error, suggesting
that averaging across estimation seeds may reduce some extrapolation errors.
The residual model produces material lower-bound and non-negativity
violations on 22.27% of calls in this scenario.

The fresh training-domain sample contains 86 interpolation and 170 boundary
contracts. The combined shock moves all 256 contracts outside the declared
parameter ranges. Across the fourteen scenarios, the maximum normalised
difference between the refined reference rules is approximately 2.49e-12.
No reference contract requires adaptive fallback.

For the residual network, the input-noise experiment increases mean
normalised error from 0.002938 to 0.004640. Across the neural candidates
and stress scenarios, the maximum normalised price difference after
arithmetic promotion is approximately 1.58e-7. This suggests that
approximation and input errors dominate the observed price precision effect.

On the twelve explanation contracts, the residual model has mean absolute
SHAP attribution error of 0.000641 averaged over inputs and contracts.
Relative strike has the largest mean absolute reference contribution
(0.083551). The ensemble agrees with the Heston local response direction
on 94.44% of significant comparisons, while gradient boosting agrees on
57.41%. The maximum numerical completeness residual is below 3e-16 for
both SHAP and integrated gradients in this run. Completeness verifies the
attribution computation. Economic fidelity requires comparison with the
reference responses.

In the nearby-input experiment, the mean residual-network SHAP vector
L1 shift is 0.006925, compared with 0.006823 for Heston. The ensemble mean
seed disagreement rises from 0.001971 in the fresh training-domain sample
to 0.011945 in the combined shock. Whether this disagreement can support
reliable error intervals requires separate calibration and coverage tests.
