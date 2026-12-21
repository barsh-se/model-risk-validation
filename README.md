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

## Quick start

The [validation report](reports/model_validation_report.md) and [published results](results/)
are available directly in the repository. To reproduce the experiments, use Python
3.10, 3.11 or 3.12 (3.12 recommended) and run the following from your terminal.
Access to the repository requires an authorised GitHub account. The demo below
saves its report and results locally under `outputs/my_run/`.

```bash
git clone https://github.com/barsh-se/model-risk-validation.git
cd model-risk-validation
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m research.run_research --profile demo \
  --output outputs/my_run/results --reports outputs/my_run/reports
```

The demo requires no API keys, market-data subscriptions or GPU. The verified
demo run with QuantLib took approximately three minutes on an Intel MacBook Pro.
The runtime varies with hardware and the Python environment. On completion,
the terminal prints the output locations and elapsed time. For example, a local
run might print the following.

```text
Saved research evidence to outputs/my_run/results and outputs/my_run/reports/model_validation_report.md
Research completed in 164.0 seconds.
```

Open `outputs/my_run/results/summary.csv` for the baseline metrics and
`outputs/my_run/reports/model_validation_report.md` for the interpretation.
The corresponding [published summary](results/summary.csv) and
[published report](reports/model_validation_report.md) remain available for
comparison. Omitting the output and report arguments regenerates the committed
`results/` and `reports/` directories.

For the additional independent QuantLib benchmark included in the published
demo, install the reference extra and enable the flag on the local run.

```bash
python -m pip install -e ".[dev,reference]"
python -m research.run_research --profile demo --quantlib \
  --output outputs/my_run/results --reports outputs/my_run/reports
```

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

## Recommended reading order

| Order | File | Focus |
|---:|---|---|
| 1 | [Validation report](reports/model_validation_report.md) | Financial motivation, results and conclusions |
| 2 | [Mathematical foundations](docs/mathematical_foundations.md) | Heston pricing and numerical methods |
| 3 | [Model specifications](docs/model_specifications.md) | Candidate architectures and estimation |
| 4 | [Acceptance criteria](docs/acceptance_criteria.md) | Predefined financial tolerances |
| 5 | [Baseline summary](results/summary.csv) | Independent holdout comparison |
| 6 | [Confirmation summary](results/confirmation_summary.csv) | Original and remediated model comparison |
| 7 | [Updated model risk register](results/remediation/remediated_risk_register.csv) | Remaining findings and their financial implications |

## Running individual stages

The batch command executes the stages in chronological order, saves local
datasets and model artifacts, verifies the provenance of each stage and
regenerates the research tables and figures. Run the individual stages from
the repository root to inspect intermediate calculations. The following
sequence includes the optional QuantLib comparison (omit `--quantlib` if
you installed only the core dependencies).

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

For a larger estimation sample, run the full profile in separate local directories.

```bash
python -m research.run_research --profile full --quantlib \
  --data-dir data/generated/full --work-dir outputs/full \
  --output outputs/full/results --reports outputs/full/reports
```

The Python notebooks in `research/` cover reference pricing, independent
validation and confirmation. Generate the demo artifacts first, install
`pip install -e ".[notebooks]"`, and open the notebooks with the project interpreter
in Cursor or Jupyter.

## Repository structure

```text
model-risk-validation/
├── README.md                  # Research overview and execution instructions
├── pyproject.toml             # Package and dependency configuration
├── Makefile                   # Common development commands
├── .github/workflows/         # Automated linting and testing
├── configs/                   # Market ranges, model specifications and criteria
├── data/                      # Reference data documentation and generated data
├── docs/                      # Mathematics, methods and limitations
├── src/derivatives_validation/ # Financial models and validation functions
├── research/                  # Executable stages and notebooks
├── results/                   # Published numerical evidence and figures
├── reports/                   # Formal model validation report
└── tests/                     # Software and financial implementation tests
```

The first run creates `data/generated/`, `models/` and `outputs/`.
These local directories contain the full datasets, fitted weights and detailed
diagnostics needed to reproduce the compact published evidence.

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

## Troubleshooting

| Issue | Resolution |
|---|---|
| Unsupported Python version | Run `python3 --version` and create the environment using Python 3.10, 3.11 or 3.12. |
| Python cannot import the package, pytest or Ruff | Activate `.venv` and run `python -m pip install -e ".[dev]"`. Use `python -m pytest` and `python -m ruff check .` to select the project's interpreter. |
| Configuration or data file is missing | Run `pwd` and confirm that the repository root contains `pyproject.toml` and `configs/`. Execute the Quick start research command or follow the individual stages in order. |
| QuantLib import fails | Install the reference extra using `python -m pip install -e ".[dev,reference]"` or run the demo without the optional flag. |
| A data or model checksum fails | Regenerate the complete demo after changing a configuration or model artifact. The checksum checks prevent accidental comparison of results from different runs. |
| The notebook cannot locate model artifacts | Complete the demo run first and select the project's `.venv` interpreter in Cursor or Jupyter. |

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
