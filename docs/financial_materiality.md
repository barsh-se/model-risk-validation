# Financial materiality and valuation uncertainty

## 1. Error interval calibration

The ensemble point valuation averages three pre-specified feedforward models.
Their sample standard deviation measures variation across estimation seeds.
A second disagreement measure uses predictions from the ridge, gradient
boosted, feedforward and residual candidates. Both measures may miss common
bias across estimators.

On the independent calibration partition, let $e_i=\hat V_i-V_i$ be the
signed monetary price error and $s_i>0$ the scale. Form scores
$\lvert e_i\rvert/(S_i s_i)$. Compare three scales:
a constant of one, ensemble standard deviation and cross-candidate standard
deviation. The latter two scales have a small positive floor.

For each market group g, use its maximum score

$$
A_g=\max_{i\in g}\frac{|\hat V_i-V_i|/S_i}{s_i}.
$$

The multiplier is the order statistic at rank
$\lceil(G+1)(1-\alpha)\rceil$ among the $G$ calibration market maxima, where
$\alpha=1-0.90$ is the nominal miscoverage level. The resulting normalised
interval has centre equal to the ensemble prediction and half-width equal
to the multiplier times the selected scale. Under exchangeable groups,
this maximum-score construction targets simultaneous coverage over contracts
within a new group. The synthetic Latin hypercube design and distribution
shifts limit a formal exchangeability guarantee. Evaluate actual empirical
coverage on holdout and stress groups and report cluster-bootstrap intervals.

For comparison, record the interval with width 1.96 times ensemble standard
deviation on either side of the estimate. This multiplier has no probability
interpretation without a calibrated error model. Report coverage, interval
width, and the Spearman association of disagreement with absolute realised
error. A calibration-derived high-disagreement threshold gives a diagnostic
flag for material errors.

## 2. Fixed derivative positions

Select eight holdout market identifiers with a fixed seed, then choose four
contracts per market by identifier. Assign signed contract quantities
(40, −25, 15, −10), sides (call, put, put, call), and a multiplier of 100.
These rules are independent of observed model errors. The experiment contains
32 fixed positions and uses one currency throughout.

For quantity $n_i$, contract multiplier $m_i$ and valuation error $e_i$,

$$
E_{net}=\sum_i n_i m_i e_i,\qquad
E_{gross}=\sum_i |n_i m_i e_i|.
$$

The cancellation fraction is $1-\lvert E_{net}\rvert/E_{gross}$, with zero assigned when
gross discrepancy is zero. Gross underlying notional equals
$\sum_i \lvert n_i m_i\rvert S_i$, based on initial spot. Normalise materiality by that
fixed denominator across scenarios. The denominator measures underlying
notional beyond the option premium.

For a common proportional spot movement, aggregate first-order and second-order
exposures using cash Delta $S\Delta$ and cash Gamma $S^2\Gamma$, each multiplied by signed
position units. Vega, Theta, Rho and Heston parameter sensitivities retain their
defined currency units. Report both signed aggregate differences and the gross
sum of absolute position exposure errors to reveal cancellation.

For scenario $s$, with superscript $0$ denoting the initial market,
the candidate P&L error is

$$
\sum_i n_i m_i
\left[(\hat V_i^s-\hat V_i^0)-(V_{H,i}^s-V_{H,i}^0)\right].
$$

This compares repricing of unchanged positions from the same starting market.
It isolates valuation approximation risk without allocation or investment
decision rules. The scenarios are deterministic conditional stresses.

## 3. Risk register

The register groups observed breaches by candidate and intended application.
The evidence records the relevant statistic, tolerance and worst scenario
or restriction, together with aggregate monetary discrepancies. A breach
ratio of two or more receives high severity. Other breaches receive
moderate severity. These labels are illustrative for the synthetic book
and require operational materiality assessment before use in a financial
institution.

Run after the valuation, sensitivity and robustness experiments:

```bash
python -m research.validate_materiality
```

The command stores interval calibration and coverage, uncertainty rank diagnostics,
fixed positions, scenario repricing, exposure errors and the open model risk
register under `outputs/materiality/`.

## 4. Initial uncertainty and materiality findings

The calibration partition comprises 96 markets with eight related contracts
per market. The holdout has 128 groups of eight contracts. The fresh stress
sample uses 64 groups of four contracts. The group-size difference affects
comparisons of simultaneous coverage.

| Ensemble interval method | Holdout contract coverage | Holdout market coverage | Mean width / spot |
|---|---:|---:|---:|
| Constant calibrated width | 98.54% | 91.41% | 0.028519 |
| Ensemble-scaled calibration | 99.12% | 92.97% | 0.064782 |
| Cross-model scaled calibration | 99.71% | 97.66% | 0.043019 |
| Raw 1.96 seed standard deviations | 66.60% | 8.59% | 0.007575 |

The raw ensemble spread has weak coverage. Group calibration improves
holdout coverage at the cost of wider intervals. The ensemble-scaled
interval achieves 92.19% group coverage in the combined shock, but
its mean width reaches 40.04% of spot. This is excessive for precise
valuation triage. At short maturities outside the training domain, the
same interval misses the 85% minimum group coverage threshold (84.38%).
Cross-model scaled coverage falls to 73.44% under the variance-parameter
stress. The holdout Spearman correlation between ensemble disagreement
and absolute error is only 0.169. Disagreement provides incomplete
information about approximation failures.

The fixed 32-position book has approximately 9.59 million currency units
of underlying gross notional.

| Candidate | Initial net valuation error | Initial gross absolute error | Largest absolute scenario P&L error |
|---|---:|---:|---:|
| Ridge | 17,546 | 86,582 | 141,116 |
| Gradient boosted | 1,319 | 97,479 | 426,518 |
| Feedforward | -2,612 | 20,998 | 54,510 |
| Ensemble | 1,536 | 26,549 | 71,154 |
| Residual | -1,001 | 21,243 | 37,707 |

The residual model's initial net discrepancy is small because errors
across positions largely cancel. Its gross absolute cash Delta error
is approximately 153,068 currency units per unit proportional spot
change. Under the combined shock its net valuation discrepancy rises
to approximately 19,442, gross absolute error to 83,502 and scenario
P&L error to 20,443 currency units. It satisfies the net valuation
materiality criterion in all fourteen book scenarios. The other
candidates breach that criterion in at least one scenario, although
the residual model still has other valuation and sensitivity failures.

The initial register contains 27 open findings across valuation accuracy,
financial consistency, financial sensitivities, stress, uncertainty
and materiality. The remediation study assesses revised models on the separate confirmation
partition.
