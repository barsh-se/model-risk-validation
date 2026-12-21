# Derivatives Model Risk Validation

This project studies whether statistical and neural pricing approximations provide
reliable valuations and financial sensitivities under Heston stochastic volatility.
It examines the consistency of the learned pricing surface, the stability of
model responses under market stress, and the financial consequences of model errors.

The central question is whether computationally efficient prices remain suitable
for valuation and risk measurement when the underlying market conditions change.
Five baseline candidates and a financially constrained neural continuation form
the comparison. Numerical and financial acceptance criteria precede evaluation
on the corresponding independent partitions.

## Financial specification

Under the risk-neutral measure, spot and instantaneous variance follow

$$
dS_t=(r-q)S_t\,dt+\sqrt{v_t}S_t\,dW_t^S,
\qquad
dv_t=\kappa(\theta-v_t)\,dt+\xi\sqrt{v_t}\,dW_t^v,
$$

with instantaneous correlation $\rho$ between the two Brownian increments.

The reference combines stable characteristic-function inversion, Black-Scholes
limiting cases, Monte Carlo simulation and an independent QuantLib comparison.
The candidate models learn spot-normalised European call prices. The common
pricing interface applies homogeneity, put-call parity and the expiration payoff.
Other financial relationships remain empirical validation questions.

## Research sequence

```text
market parameters and option contracts
    -> reference pricing and numerical verification
    -> grouped synthetic data and frozen model specifications
    -> candidate estimation and development diagnostics
    -> holdout valuation, financial consistency and Greek validation
    -> explanation, market stress and precision diagnostics
    -> error interval calibration and fixed-book financial materiality
    -> constrained estimation and independent confirmation
    -> results, figures and model risk register
```

Synthetic Heston values isolate approximation errors conditional on the
reference specification. The five data partitions keep training, development,
calibration, holdout and confirmation market groups separate.
Additional stress configurations use distinct reproducible seeds.

## Principal findings

The committed demo results cover 7,680 contracts across 960 market groups.
The holdout contains 1,024 contracts from 128 groups.

| Candidate | Holdout MAE / spot | Scaled Gamma MAE | Stress scenarios passed |
|---|---:|---:|---:|
| Polynomial ridge | 0.9368% | 0.576611 | 0/14 |
| Gradient boosted trees | 0.6710% | 329.177649 | 4/14 |
| Feedforward | 0.3341% | 0.213772 | 7/14 |
| Ensemble | 0.2978% | 0.227748 | 8/14 |
| Residual | 0.2629% | 0.159769 | 10/14 |

Every baseline candidate exceeds the 0.25% pricing MAE limit and the 0.10
scaled Gamma MAE limit. The residual model has the lowest holdout valuation
error but produces material lower-bound violations on 5.66% of calls.
Gradient boosting exhibits sensitivity instability and substantial strike
convexity failures.

![Holdout pricing accuracy and bootstrap intervals](results/figures/valuation_accuracy.png)

The constrained residual continuation reduces call lower-bound violations
from 5.76% to 3.32% on the fresh confirmation set. Its spot-scaled Gamma
MAE falls from 0.165736 to 0.124263. The matched price-only continuation
achieves a lower valuation MAE than the constrained version. Improvements in
financial consistency coexist with unresolved sensitivity and stress findings.

![Independent confirmation of model remediation](results/figures/remediation.png)

The [validation report](reports/model_validation_report.md) presents the
financial assessment, numerical benchmarks and principal limitations in full.
The [updated model risk register](results/remediation/remediated_risk_register.csv)
records the specific findings and remediation status.

## Setup and execution

From the repository root, use Python 3.10, 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,reference]"
python -m pytest
python -m ruff check .
python -m research.run_research --profile demo --quantlib
```

The core project runs with `pip install -e ".[dev]"` and the research command
without the optional `--quantlib` flag. The demo uses CPU estimation and
takes a few minutes on a laptop. QuantLib provides an additional independent
implementation comparison.

The batch command executes the stages in chronological order, saves local
datasets and model artifacts, verifies the provenance of each stage and
regenerates the committed research tables and figures. To run the individual
stages from the root:

```bash
python -m research.generate_data --profile demo --quantlib
python -m research.fit_models
python -m research.validate_valuation
python -m research.validate_sensitivities
python -m research.validate_robustness
python -m research.validate_materiality
python -m research.validate_remediation
python -m research.report_results
```

For a larger estimation sample, run the full profile in separate local directories:

```bash
python -m research.run_research --profile full --quantlib \
  --data-dir data/generated/full --work-dir outputs/full \
  --output outputs/full/results --reports outputs/full/reports
```

The Python notebooks in `research/` cover reference pricing, independent
validation and confirmation. Generate the demo artifacts first, install
`pip install -e ".[notebooks]"`, and open the notebooks with the project interpreter
in Cursor or Jupyter.

## Package map

- `contracts.py` and `market.py` define European instruments and market parameters.
- `pricing.py`, `monte_carlo.py` and `benchmarks.py` implement and verify reference prices.
- `data.py` generates grouped synthetic samples and checks numerical integrity.
- `models.py` and `estimation.py` define, fit and persist the pricing candidates.
- `validation.py`, `sensitivities.py`, `sensitivity_validation.py` and `hedging.py`
  assess pricing surfaces, Greeks and controlled hedge errors.
- `explainability.py` and `stress.py` compare feature responses, attribution and
  robustness against Heston.
- `uncertainty.py`, `materiality.py` and `model_risk.py` assess intervals, fixed
  option positions and model findings.
- `remediation.py` and `confirmation.py` implement the augmented estimation
  objective and confirmation criteria.
- `provenance.py`, `figures.py` and `reporting.py` verify result manifests and
  produce the research outputs.

The package source lives under `src/derivatives_validation/`. Configuration
files specify parameter distributions, model estimation, financial tolerances
and stress scenarios. Tests distinguish correct software behaviour from candidate
financial failures. CI runs linting and the test suite under Python 3.10 and 3.12.
With the project environment active, `pre-commit install` optionally enables
the same lint check before local commits.

## Research evidence

| Output | Contents |
|---|---|
| [results/summary.csv](results/summary.csv) | Baseline valuation, sensitivities and stress findings |
| [results/confirmation_summary.csv](results/confirmation_summary.csv) | Matched remediation comparison |
| [results/data/](results/data/) | Reference quality, parameter coverage and numerical benchmarks |
| [results/valuation/](results/valuation/) | Error distributions, confidence intervals and no-arbitrage diagnostics |
| [results/sensitivities/](results/sensitivities/) | Greek errors, step-size comparisons and hedge losses |
| [results/robustness/](results/robustness/) | SHAP, integrated gradients, economic response and market stress |
| [results/materiality/](results/materiality/) | Calibrated intervals, fixed positions, exposures and initial risk register |
| [results/remediation/](results/remediation/) | Confirmation, timing, continuation histories and updated findings |
| [reports/model_validation_report.md](reports/model_validation_report.md) | Formal model assessment |

Git tracks the compact research evidence and the run manifest. Generated
contract-level datasets, detailed local predictions and fitted weights remain
in ignored directories. Package versions, configuration hashes, data hashes,
artifact checksums and stage hashes enter the run manifest.

## Methodology and limitations

See [mathematical foundations](docs/mathematical_foundations.md),
[data methodology](docs/data_methodology.md), [benchmark methodology](docs/benchmark_methodology.md),
[model specifications](docs/model_specifications.md), [acceptance criteria](docs/acceptance_criteria.md)
and the [research design](docs/research_design.md). The formal report links the
individual validation, explanation, materiality and remediation methodology notes.
Academic and technical sources appear in [references](docs/references.md).

Agreement with Heston establishes conditional approximation accuracy. Empirical
valuation requires observed option quotes, calibrated parameters, curve inputs,
liquidity and model-specification assessment. The hypothetical book and deterministic
stress scenarios quantify model error within the experiment. The financial
acceptance tolerances require application-specific justification before operational
use. See [model limitations](docs/model_limitations.md).
