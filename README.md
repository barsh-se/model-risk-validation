# Derivatives Model Risk Validation

This project examines the reliability of statistical and neural approximations to European
option prices under Heston stochastic volatility. Valuation error, no-arbitrage conditions,
financial sensitivities and approximation uncertainty determine whether a candidate is
suitable for a specified financial use.

## Research sequence

```text
market parameters and option contracts
    -> reference valuation and numerical convergence
    -> grouped synthetic data and frozen estimation specifications
    -> candidate pricing models
    -> independent valuation and sensitivity validation
    -> financial consistency, explanation and stress diagnostics
    -> uncertainty, financial materiality and remediation
```

The reference model defines a controlled experiment. Agreement with its synthetic prices
establishes approximation accuracy within the stated assumptions. Empirical validation
against observed option markets requires separate data and calibration.

## Setup

Open the repository root in Cursor. Use Python 3.10, 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
```

Generate the synthetic reference datasets and independent numerical benchmarks:

```bash
python -m research.generate_data --profile demo
```

Use `--profile full` to increase the number of sampled market configurations.
The command writes partitioned price data, quality checks, parameter coverage,
Monte Carlo comparisons and a configuration manifest under `data/generated/`.

Estimate the candidate pricing models on training and development data:

```bash
python -m research.fit_models
```

This saves fitted models and development diagnostics in `models/demo/`.

Evaluate the frozen model artifacts and predefined financial restrictions:

```bash
python -m research.validate_valuation
```

The command verifies provenance, opens the holdout partition and writes valuation
and financial consistency diagnostics to `outputs/valuation/`.

Validate Greeks and the financial impact of incorrect delta estimates:

```bash
python -m research.validate_sensitivities
```

This writes reference and candidate sensitivities, step-size comparisons and
controlled hedge scenarios to `outputs/sensitivities/`.

Evaluate model explanations, market stress and numerical robustness:

```bash
python -m research.validate_robustness
```

The command writes attribution, economic response, stress scenario, input-error
and precision diagnostics to `outputs/robustness/`.

Calibrate error intervals and assess financial materiality:

```bash
python -m research.validate_materiality
```

This reads the earlier validation summaries and writes uncertainty, fixed option
book and risk register outputs to `outputs/materiality/`.

Fit financially constrained and matched continuation models, then evaluate
their reliability on fresh confirmation data:

```bash
python -m research.validate_remediation
```

This records constrained estimation, confirmation, timing and updated findings
under `outputs/remediation/`.

## Research protocol

See [research design](docs/research_design.md) for the proposed numerical methodology,
partitioning scheme and validation sequence. The project records provisional financial
acceptance tolerances in `configs/validation_criteria.yaml` before evaluating candidate
models on holdout observations.

The [mathematical foundations](docs/mathematical_foundations.md) describe the
reference valuation formulas and numerical checks. The implementation and experiments
follow the stages described in the research design.

See [data methodology](docs/data_methodology.md) and
[benchmark methodology](docs/benchmark_methodology.md) for the sampling and numerical
verification protocols.
The [model specifications](docs/model_specifications.md) describe the estimation
objectives and candidate architectures.
See [validation methodology](docs/validation_methodology.md) and
[acceptance criteria](docs/acceptance_criteria.md) for the financial evaluation rules.
The [sensitivity methodology](docs/sensitivity_methodology.md) defines the Greeks
and static hedge experiment.
See [robustness methodology](docs/robustness_methodology.md) for the explanation
and stress design.
The [financial materiality](docs/financial_materiality.md) notes define the grouped
interval calibration, fixed positions and model risk register.
See [remediation methodology](docs/remediation_methodology.md) for the augmented
loss and confirmation protocol.
