# Validation methodology

## 1. Independent valuation assessment

Model fitting uses the training and development partitions. The evaluation command
checks the model specification, previously recorded data hashes and fitted model
artifact checksums before scoring the independent holdout.

For contract $i$, with reference value $V$ and approximation $\hat V$, define the signed
error and normalised error:

$$
e_i=\hat V_i-V_i,\qquad \tilde e_i=e_i/S_i.
$$

For $n$ contracts and errors $a_i$ in either unit system, the principal metrics are

$$
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|a_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}a_i^2},\qquad
\mathrm{Bias}=\frac{1}{n}\sum_{i=1}^{n}a_i.
$$

The tables also report median, maximum, 95th and 99th percentiles of absolute
errors in currency and spot units.
Price normalisation permits comparisons across different spot levels.

For the bootstrap intervals, resample market identifiers with replacement and retain all
contracts belonging to each sampled market. This preserves dependence among options on
the same market parameter configuration. The 95% percentile intervals estimate sampling
variation over the synthetic market design. They do not include Heston specification risk.

Conditional diagnostics partition the holdout by relative strike, maturity, initial and
long-run volatility, correlation, interest rate, variance mean reversion and volatility
of variance. A separate Feller-margin analysis compares markets above and below the
variance boundary criterion. Report contract and market counts for each bucket.

## 2. Financial consistency

For each contract, vary spot and strike individually by plus and minus 2% with the
other inputs held constant. Write $h_S=0.02S$ and $h_K=0.02K$. For calls,
the inequalities are

$$
C(S-h_S,K)\le C(S,K)\le C(S+h_S,K),
\quad C(S,K-h_K)\ge C(S,K)\ge C(S,K+h_K),
$$

$$
C(S,K-h_K)-2C(S,K)+C(S,K+h_K)\ge0.
$$

Put inequalities have the opposite monotonic directions and the same convexity
requirement. A separate test scales spot and strike by 1.5 and compares the
rescaled output. Record bounds, non-negativity, expiration and put-call parity.

The reported violation magnitude is the positive distance from the relevant
inequality or equality. Monotonicity takes the larger of the two one-sided violations.
Convexity measures the currency difference of the symmetric strike butterfly.
The numerical frequency uses a tolerance of 1e-7 in spot units; the material
frequency uses 1e-4. Frequency and magnitude describe distinct aspects of model risk.

Normalised pricing, parity-derived puts and exact expiration produce structural
restrictions in the shared interface. The resulting tests measure implementation
consistency. The observed spot and strike monotonicity, convexity and bounds
remain diagnostic of the learned pricing surface.

## 3. Execution

```bash
python -m research.validate_valuation
```

The command writes contract-level pricing errors, aggregate statistics with
bootstrap intervals, conditional diagnostics, financial consistency and acceptance
results to `outputs/valuation/`. The validation design records the perturbation
sizes, conditional bins and bootstrap settings. Each candidate is assessed using
the same numerical thresholds and market draws.

## 4. Initial holdout findings

The frozen demo candidates were evaluated on 1,024 contracts from 128 market groups.
Call and put errors agree to floating-point precision because the interface
derives put prices from parity.

| Candidate | MAE / spot | Clustered 95% MAE interval | 95th percentile absolute error / spot |
|---|---:|---:|---:|
| Ridge | 0.009368 | [0.008880, 0.009901] | 0.023516 |
| Gradient boosted | 0.006710 | [0.006127, 0.007366] | 0.018166 |
| Feedforward | 0.003341 | [0.003081, 0.003590] | 0.009548 |
| Ensemble | 0.002978 | [0.002699, 0.003245] | 0.008635 |
| Residual | 0.002629 | [0.002381, 0.002871] | 0.007302 |

All candidates exceed the predefined point-estimate MAE limit of 0.0025.
The residual model comes closest, with an interval spanning the limit.
Its average signed normalised error is -0.000295, and its mean normalised
absolute error rises to 0.005598 for maturities of up to three months
(60 contracts across 60 markets).

The residual call surface produces material lower-bound violations on 5.66%
of contracts and negative values on 3.71%. Its largest normalised lower-bound
violation is approximately 0.02268. Spot and strike monotonicity each fail
materially on 2.44% of calls. The gradient boosted model produces material
strike convexity violations on 45.80% of calls under the stated butterfly
perturbation. Each of these frequencies exceeds the predefined 1% limit.

The holdout evidence identifies shortcomings in the pricing surfaces even
where the aggregate errors are comparatively small. The sensitivity
and remediation experiments test the financial consequences and whether
financially motivated restrictions reduce these failures on fresh data.
