# Derivatives valuation model validation report

The report uses the **demo** configuration. See the [run manifest](../results/manifest.json) for package versions, input hashes and generated evidence.

## 1. Executive summary

The study evaluates approximations to European option prices under risk-neutral Heston dynamics. Residual gives the lowest normalised holdout MAE (0.2629%). The specified limit is 0.25%. The constrained continuation reduces confirmation Delta MAE from 0.0176 to 0.0114 and reduces financial consistency failures. Material sensitivity and stress weaknesses remain. The initial model risk register contains 27 findings, of which 17 have high severity under the research classification. No candidate meets every confirmation criterion.

## 2. Financial application and intended use

The intended application is repeated mark-to-model valuation and scenario risk calculation for European equity calls and puts. A controlled numerical benchmark isolates approximation risk conditional on the chosen stochastic volatility specification. Treat pricing, financial sensitivities and stress valuation as separate use cases. A full valuation process requires observed option quotes, calibrated market inputs, valuation controls and independent model approval.

## 3. Mathematical model specifications

Under the risk-neutral measure, spot follows geometric diffusion with instantaneous variance governed by a mean-reverting square-root process. Correlated shocks drive the spot and variance processes. Heston prices use characteristic-function Fourier inversion with a Black-Scholes control variate. The deterministic-variance limit provides an analytical check. Full-truncation Monte Carlo supplies a separate simulation method. Each approximation predicts call value divided by spot from relative strike and eight additional financial inputs. Expiry, homogeneity and put-call parity enter through the pricing representation.

See [Mathematical foundations](../docs/mathematical_foundations.md), [Model specifications](../docs/model_specifications.md).

## 4. Data methodology

Scrambled Latin hypercube designs vary market parameters separately from contract maturity and relative strike. A market group never crosses a fitting and evaluation partition. Training uses only the training set, stopping and continuation selection use development data, and interval calibration uses its own partition. Holdout observations assess frozen baseline models. Confirmation observations assess frozen remediation models fitted after baseline findings.

| Partition | Contracts | Markets | Bound failures | Negative Feller fraction |
| --- | --- | --- | --- | --- |
| train | 4096 | 512 | 0 | 33.98% |
| development | 768 | 96 | 0 | 35.42% |
| calibration | 768 | 96 | 0 | 36.46% |
| holdout | 1024 | 128 | 0 | 35.16% |
| confirmation | 1024 | 128 | 0 | 32.03% |

Reference data contain 7,680 contracts. The generator records 0 non-finite values and 0 duplicate identifiers. See [coverage and quality](../results/data/quality_summary.csv).

## 5. Assessment of model design

Polynomial ridge regression sets a low-complexity baseline and permits smooth analytical responses to inputs. Gradient boosted trees add non-linear interactions but have discontinuous responses to perturbations. Feedforward and residual networks use smooth activations for derivative calculations. The ensemble averages three independently seeded feedforward estimates. The constrained continuation adds penalties for financial relationships and selected Greeks.

| Estimation model | Development MAE / spot | Parameters | Fit seconds |
| --- | --- | --- | --- |
| ridge | 0.009339 | 55 | 0.052 |
| gradient_boosted | 0.006290 | n/a | 0.497 |
| feedforward_seed_4101 | 0.003596 | 9,025 | 3.293 |
| feedforward_seed_4102 | 0.003374 | 9,025 | 2.079 |
| feedforward_seed_4103 | 0.003552 | 9,025 | 2.078 |
| ensemble | 0.003195 | 27,075 | 7.449 |
| residual | 0.002724 | 17,345 | 3.045 |

Training-only scaling and pre-specified model configurations help preserve evaluation integrity. The development evidence allows comparison of additional capacity and regularisation. See the documented market coverage, training curves and [model specifications](../docs/model_specifications.md).

## 6. Independent benchmark results

The numerical comparison evaluates 18 call/put and time-grid combinations. The maximum absolute fixed-rule pricing difference versus adaptive integration is 2.96e-08 currency units. 18 of 18 Monte Carlo sampling intervals contain the adaptive Heston reference. The simulation path count and grid size affect sampling and discretisation error separately. Correlated observations across option types and grids limit interpretation of the interval count.

QuantLib 1.44.1 independently prices 6 matched-day-count European contracts. 6 comparisons pass the specified tolerance. The largest absolute price difference divided by spot is 9.67e-12. See [matched-maturity comparison](../results/data/quantlib_benchmarks.csv).

![Independent Monte Carlo benchmarks](../results/figures/numerical_benchmarks.png)

## 7. Valuation accuracy

| Candidate | MAE / spot | RMSE / spot | 95% MAE interval | p95 absolute / spot | Signed bias / spot |
| --- | --- | --- | --- | --- | --- |
| Ridge | 0.9368% | 1.20% | [0.89%, 0.99%] | 2.35% | -0.000275 |
| Boosted trees | 0.6710% | 0.91% | [0.61%, 0.74%] | 1.82% | 0.000863 |
| Feedforward | 0.3341% | 0.47% | [0.31%, 0.36%] | 0.95% | 0.000069 |
| Ensemble | 0.2978% | 0.43% | [0.27%, 0.32%] | 0.86% | -0.000148 |
| Residual | 0.2629% | 0.37% | [0.24%, 0.29%] | 0.73% | -0.000295 |

5 of the 5 candidates exceed the predefined MAE limit. The largest conditional MAE bucket for Residual is maturity (-0.001, 0.25] (0.56%, 60 contracts). The complete conditional table records denominators and signed bias for each financial range. Parity-derived puts have the same absolute pricing errors.

![Holdout valuation accuracy](../results/figures/valuation_accuracy.png)

## 8. Financial consistency

| Candidate | Negative | Lower bound | Spot monotonicity | Strike monotonicity | Strike convexity |
| --- | --- | --- | --- | --- | --- |
| Ridge | 5.47% | 10.25% | 5.37% | 8.30% | 0.00% |
| Boosted trees | 1.56% | 2.93% | 2.15% | 5.08% | 45.80% |
| Feedforward | 3.03% | 4.98% | 3.12% | 3.22% | 0.00% |
| Ensemble | 3.52% | 5.66% | 3.32% | 3.81% | 0.00% |
| Residual | 3.71% | 5.66% | 2.44% | 2.44% | 0.00% |

The table uses material call violation frequencies relative to initial spot. The maximum material frequency allowed per relationship is 1.00%. The detailed table records numerical and material frequencies, amounts, upper bounds, parity, homogeneity and expiry for both option types. Local perturbations test the pricing surface at selected contracts.

![Financial consistency](../results/figures/financial_consistency.png)

## 9. Sensitivity estimation

| Candidate | Delta MAE | Scaled Gamma MAE | Vega MAE / spot | Additional hedge loss p95 |
| --- | --- | --- | --- | --- |
| Ridge | 0.081531 | 0.576611 | 0.000339 | 1.9762 |
| Boosted trees | 0.423363 | 329.177649 | 0.001217 | 9.5869 |
| Feedforward | 0.026218 | 0.213772 | 0.000222 | 0.5796 |
| Ensemble | 0.025273 | 0.227748 | 0.000194 | 0.6301 |
| Residual | 0.017782 | 0.159769 | 0.000187 | 0.4176 |

Reference spot-scaled Gamma varies by a mean of at most 2.92e-05 across the tested finite-difference step sizes. The tree surfaces have substantial step-size dependence. Neural automatic differentiation uses float64 arithmetic to control numerical cancellation. Price errors and sensitivity errors can differ materially at individual contracts. The hedge loss statistic measures incremental adverse losses in the fixed instantaneous-scenario grid per long option.

![Sensitivity errors](../results/figures/sensitivity_accuracy.png)

## 10. Explainability

| Candidate | Mean absolute SHAP error / spot | Local sign agreement |
| --- | --- | --- |
| Ridge | 0.001921 | 92.59% |
| Boosted trees | 0.001992 | 57.41% |
| Feedforward | 0.000829 | 91.67% |
| Ensemble | 0.000667 | 94.44% |
| Residual | 0.000641 | 92.59% |

Exact interventional SHAP uses a common training background for each candidate and Heston. Integrated gradients provide an additional network attribution with maximum completeness residual 1.67e-16. Relative strike, maturity and variance responses enter the economic interpretation. The local perturbation test and partial-dependence curves compare actual response direction and magnitude. Contributions depend on background and intervention choice.

![Attribution and response comparison](../results/figures/explainability.png)

## 11. Robustness and stress testing

| Candidate | Scenario passes | Combined-shock p95 / spot | Noisy-input MAE / spot |
| --- | --- | --- | --- |
| Ridge | 0/14 | 26.58% | 1.04% |
| Boosted trees | 4/14 | 5.97% | 0.69% |
| Feedforward | 7/14 | 4.96% | 0.53% |
| Ensemble | 8/14 | 3.32% | 0.49% |
| Residual | 10/14 | 4.27% | 0.46% |

The reference-checked scenarios cover 14 distinct market conditions. The declared-domain classification distinguishes interpolation, boundary and extrapolation cases. Extreme spot, correlation, maturity and variance shocks expose larger pricing discrepancies. The largest price change under arithmetic promotion is 1.58e-07 of spot. The full precision, input-noise and seed-specific diagnostics accompany the stress error table.

![Stress valuation errors](../results/figures/stress_accuracy.png)

## 12. Model uncertainty

| Interval method | Contract coverage | Market coverage | Mean width / spot |
| --- | --- | --- | --- |
| constant_width | 98.54% | 91.41% | 2.85% |
| ensemble_scaled | 99.12% | 92.97% | 6.48% |
| model_disagreement_scaled | 99.71% | 97.66% | 4.30% |
| raw_1_96_ensemble_sd | 66.60% | 8.59% | 0.76% |

Raw disagreement and calibrated error intervals differ. The grouped calibration targets 90.00% market-group coverage. 14 calibrated method-scenario combinations fall below the operational coverage threshold in this experiment. The holdout ensemble disagreement has Spearman association 0.169 with realised absolute error. Interval width and the coverage under distribution shift limit its use as a standalone valuation control.

![Uncertainty coverage and width](../results/figures/uncertainty.png)

## 13. Financial materiality

The fixed book has 32 signed positions with underlying gross notional 9,591,662.62 currency units. The report assesses signed and gross errors and exposes cancellation across long and short contracts.

| Candidate | Base net error | Base gross abs. error | Gross cash Delta error | Worst abs. scenario P&L error |
| --- | --- | --- | --- | --- |
| Ridge | 17,546 | 86,582 | 807,795 | 141,116 |
| Boosted trees | 1,319 | 97,479 | 5,044,195 | 426,518 |
| Feedforward | -2,612 | 20,998 | 257,999 | 54,510 |
| Ensemble | 1,536 | 26,549 | 225,864 | 71,154 |
| Residual | -1,001 | 21,243 | 153,068 | 37,707 |

Cash Delta measures first-order currency exposure to a proportional spot change. Scenario P&L compares the revaluation of fixed positions from the same reference market. The materiality criterion uses baseline gross underlying notional and net book discrepancy. Gross position-level errors require separate controls.

![Fixed-book materiality](../results/figures/materiality.png)

## 14. Identified model risks and limitations

| Finding category | Open findings |
| --- | --- |
| financial_consistency | 5 |
| materiality | 4 |
| sensitivities | 5 |
| stress | 5 |
| uncertainty | 3 |
| valuation | 5 |

The [model risk register](../results/materiality/model_risk_register.csv) links findings to measured breaches, financial materiality, severity and mitigations. Limitations include a conditional Heston reference, synthetic parameter sampling, discrete stress grids, finite calibration groups and the simplified hypothetical book. See [model limitations](../docs/model_limitations.md).

## 15. Model remediation results

The original residual weights initialise a matched price-only continuation and a continuation with financial bounds, monotonicity, convexity and derivative penalties. The confirmation market configurations and stress draws are fresh.

| Candidate | MAE / spot | Call lower-bound violations | Delta MAE | Scaled Gamma MAE | Combined shock p95 / spot | Failed criteria |
| --- | --- | --- | --- | --- | --- | --- |
| Residual | 0.2535% | 5.76% | 0.017613 | 0.165736 | 4.26% | 27 |
| Price-only refit | 0.2098% | 5.37% | 0.014845 | 0.157347 | 3.87% | 25 |
| Constrained | 0.2320% | 3.32% | 0.011440 | 0.124263 | 3.14% | 24 |

Price-only continuation MAE is 0.2098%. The constrained continuation reduces call lower-bound failures to 3.32% and Gamma error to 0.1243. The result demonstrates the trade-off between price fitting, local financial reliability and out-of-domain behaviour. The constrained model's grouped interval coverage and stress decisions remain separate from the valuation acceptance result.

At batch size 1,024, the local median CPU pricing time is 187.68 microseconds per Heston contract and 1.44 microseconds per constrained-model contract. These timings include interface overhead and depend on hardware. The [confirmation decision table](../results/remediation/confirmation_decisions.csv) and [updated register](../results/remediation/remediated_risk_register.csv) retain failures.

![Independent remediation confirmation](../results/figures/remediation.png)

## 16. Final assessment

The controlled experiment supports rapid approximate valuation inside parts of the declared domain. It also identifies material price-bound, curvature, extrapolation and uncertainty restrictions. Under the predefined acceptance protocol, the candidates require further validation before unrestricted financial use. For testing or triage, any proposed use requires explicit bounds, reference-pricing fallbacks and sensitivity controls. Empirical model validation requires calibrated market evidence, observed execution conditions and ongoing review.

See [Acceptance criteria](../docs/acceptance_criteria.md), [Research references](../docs/references.md).
