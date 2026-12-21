from __future__ import annotations

import json
import os
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from .data import load_yaml
from .figures import (
    BASELINE,
    CONTINUATIONS,
    NAMES,
    attribution_figure,
    consistency_figure,
    materiality_figure,
    numerical_figure,
    remediation_figure,
    sensitivity_figure,
    stress_figure,
    uncertainty_figure,
    valuation_figure,
)
from .provenance import file_hash, verify_stage_manifest

SUMMARY_FILES = {
    "valuation": ("valuation_accuracy", "conditional_performance", "financial_consistency",
                  "valuation_acceptance"),
    "sensitivities": ("sensitivity_accuracy", "differentiation_convergence",
                      "sensitivity_acceptance", "hedging_summary"),
    "robustness": ("stress_accuracy", "stress_consistency", "stress_reference_checks",
                   "precision_stability", "stress_seed_stability", "input_noise",
                   "shap_attributions", "shap_feature_summary", "explanation_stability",
                   "integrated_gradients", "attribution_seed_stability", "local_response",
                   "economic_response_summary", "partial_dependence"),
    "materiality": ("interval_calibration", "uncertainty_coverage", "uncertainty_rank_diagnostics",
                    "fixed_positions", "portfolio_materiality", "position_materiality",
                    "aggregate_greeks", "model_risk_register"),
    "remediation": ("valuation_accuracy", "conditional_performance", "financial_consistency",
                    "valuation_acceptance", "sensitivity_accuracy", "sensitivity_acceptance",
                    "differentiation_convergence", "hedging_summary", "stress_accuracy",
                    "stress_consistency", "stress_reference_checks", "precision_stability",
                    "input_noise", "confirmation_interval_calibration",
                    "confirmation_interval_coverage", "fixed_positions", "portfolio_materiality",
                    "aggregate_greeks", "inference_efficiency", "confirmation_decisions",
                    "remediated_risk_register", "remediation_training_history",
                    "remediation_estimation_summary"),
}


def _table(headers: list[str], rows: list[list[str]]) -> str:
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join(["---"] * len(headers)) + " |"
    lines = ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
             for row in rows]
    return "\n".join([header, divider, *lines])


def _num(value: float, digits: int = 6) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:,.{digits}f}"


def _pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def _calls(table: pd.DataFrame) -> pd.DataFrame:
    return table.query("option_type == 'call'").set_index("model")


def _read_tables(results: Path) -> dict[str, pd.DataFrame]:
    return {
        f"{stage}/{name}": pd.read_csv(results / stage / f"{name}.csv")
        for stage, names in SUMMARY_FILES.items() for name in names
    }


def _summary(
    tables: dict[str, pd.DataFrame], *, confirmation: bool = False
) -> pd.DataFrame:
    prefix = "remediation" if confirmation else "valuation"
    models = CONTINUATIONS if confirmation else BASELINE
    accuracy = _calls(tables[f"{prefix}/valuation_accuracy"]).loc[models]
    sensitivity_prefix = "remediation" if confirmation else "sensitivities"
    greeks = tables[f"{sensitivity_prefix}/sensitivity_acceptance"].query(
        "option_type == 'call'"
    ).pivot(index="model", columns="greek", values="observed")
    financial = tables[f"{prefix}/financial_consistency"].query(
        "option_type == 'call'"
    ).pivot(index="model", columns="check", values="material_frequency")
    stress_prefix = "remediation" if confirmation else "robustness"
    stress = tables[f"{stress_prefix}/stress_accuracy"].query(
        "option_type == 'call' and regime == 'all'"
    )
    stressed = stress.query("scenario == 'combined_equity_volatility_shock'").set_index("model")
    portfolio_prefix = "remediation" if confirmation else "materiality"
    portfolio = tables[f"{portfolio_prefix}/portfolio_materiality"]
    hedge = _calls(tables[f"{sensitivity_prefix}/hedging_summary"])
    rows = []
    for model in models:
        book = portfolio.loc[portfolio["model"] == model]
        model_stress = stress.loc[stress["model"] == model]
        rows.append({
            "model": model, "mae_spot": accuracy.loc[model, "mae_spot"],
            "rmse_spot": accuracy.loc[model, "rmse_spot"],
            "p95_absolute_spot": accuracy.loc[model, "p95_absolute_spot"],
            "lower_bound_frequency": financial.loc[model, "lower_bound"],
            "delta_mae": greeks.loc[model, "delta"], "gamma_mae": greeks.loc[model, "gamma"],
            "vega_mae_spot": greeks.loc[model, "vega"],
            "stress_scenarios_passed": int(model_stress["passed_stress_p95"].sum()),
            "stress_scenarios": len(model_stress),
            "combined_stress_p95": stressed.loc[model, "p95_absolute_spot"],
            "p95_adverse_hedge_loss": hedge.loc[model, "p95_adverse_incremental_loss"],
            "worst_absolute_book_pnl_error": book["net_scenario_pnl_error"].abs().max(),
        })
    return pd.DataFrame(rows)


def _report(
    results: Path, tables: dict[str, pd.DataFrame], criteria: dict, profile: str,
    relative_results: str, relative_docs: str, quantlib: bool,
) -> str:
    baseline = pd.read_csv(results / "summary.csv").set_index("model")
    confirmation = pd.read_csv(results / "confirmation_summary.csv").set_index("model")
    risk = tables["materiality/model_risk_register"]
    accuracy = _calls(tables["valuation/valuation_accuracy"]).loc[BASELINE]
    best = accuracy["mae_spot"].idxmin()
    revised = confirmation.loc["constrained"]
    original = confirmation.loc["residual"]
    control = confirmation.loc["unconstrained_refit"]
    decisions = tables["remediation/confirmation_decisions"]
    baseline_findings = len(risk)
    high = int((risk["severity"] == "high").sum())
    best_label = NAMES[best]
    docs = relative_docs
    res = relative_results

    quality = pd.read_csv(results / "data/quality_summary.csv")
    numerical = pd.read_csv(results / "data/numerical_benchmarks.csv")
    development = pd.read_csv(results / "estimation/development_metrics.csv")
    max_quad = numerical["quadrature_error"].abs().max()
    interval_count = int(numerical["reference_in_mc_interval"].sum())
    ql_text = ""
    if quantlib:
        independent = pd.read_csv(results / "data/quantlib_benchmarks.csv")
        ql_text = (
            f"QuantLib {independent['quantlib_version'].iloc[0]} independently prices "
            f"{len(independent)} matched-day-count European contracts. "
            f"{int(independent['within_tolerance'].sum())} comparisons pass the "
            "specified tolerance. The largest absolute price difference divided by spot is "
            f"{independent['absolute_error_spot'].max():.2e}. "
            f"See [matched-maturity comparison]({res}/data/quantlib_benchmarks.csv)."
        )

    conditional = tables["valuation/conditional_performance"].query(
        "model == @best and option_type == 'call'"
    ).sort_values("mae_spot", ascending=False).iloc[0]
    financial = tables["valuation/financial_consistency"].query("option_type == 'call'").pivot(
        index="model", columns="check", values="material_frequency"
    ).loc[BASELINE]
    stress = tables["robustness/stress_accuracy"].query(
        "option_type == 'call' and regime == 'all'"
    )
    uncertainty = tables["materiality/uncertainty_coverage"].query("regime == 'all'")
    holdout_intervals = uncertainty.query("scenario == 'holdout'")
    book = tables["materiality/portfolio_materiality"]
    base_book = book.query("scenario == 'book_base'").set_index("model").loc[BASELINE]
    greek = tables["materiality/aggregate_greeks"].query("greek == 'delta'").set_index("model")
    local = tables["robustness/local_response"]
    signs = local.loc[local["sign_evaluable"]].groupby("model")["same_sign"].mean()
    shap = tables["robustness/shap_feature_summary"].groupby("model")[
        "mean_absolute_shap_error"
    ].mean()
    ig = tables["robustness/integrated_gradients"]["completeness_error"].abs().max()
    precision = tables["robustness/precision_stability"]["arithmetic_precision_max_spot"].max()
    noise = _calls(tables["robustness/input_noise"])
    timing = tables["remediation/inference_efficiency"]
    max_batch = int(timing["batch_contracts"].max())
    batch = timing.query("batch_contracts == @max_batch").set_index("model")
    status = decisions.groupby("model")["failed_count"].sum()
    qualification = (
        "No candidate meets every confirmation criterion."
        if (status > 0).all() else "See the confirmation decision table for acceptable uses."
    )
    above_mae_limit = int(
        (accuracy["mae_spot"] > criteria["valuation"]["mean_absolute_spot_normalised"]).sum()
    )
    sensitivity = tables["sensitivities/differentiation_convergence"]
    ref_gamma = sensitivity.query("model == 'heston_reference' and greek == 'gamma'")["mae"]
    uncertainty_fail = uncertainty[
        uncertainty["calibrated"] & uncertainty["passed_coverage"].eq(False)
    ]
    ranks = tables["materiality/uncertainty_rank_diagnostics"]
    rank = ranks.query("scenario == 'holdout' and measure == 'ensemble_disagreement'").iloc[0]
    references = [
        f"[Mathematical foundations]({docs}/mathematical_foundations.md)",
        f"[Model specifications]({docs}/model_specifications.md)",
        f"[Acceptance criteria]({docs}/acceptance_criteria.md)",
        f"[Research references]({docs}/references.md)",
    ]

    sections = [
        "# Derivatives valuation model validation report",
        f"The report uses the **{profile}** configuration. "
        f"See the [run manifest]({res}/manifest.json) "
        "for package versions, input hashes and generated evidence.",
        "## 1. Executive summary",
        f"The study evaluates approximations to European option prices under risk-neutral Heston "
        f"dynamics. {best_label} gives the lowest normalised holdout MAE "
        f"({_pct(accuracy.loc[best, 'mae_spot'], 4)}). "
        f"The specified limit is {_pct(criteria['valuation']['mean_absolute_spot_normalised'])}. "
        f"The constrained continuation reduces confirmation Delta MAE from "
        f"{original['delta_mae']:.4f} to {revised['delta_mae']:.4f} and reduces financial "
        "consistency failures. Material sensitivity and stress weaknesses remain. "
        f"The initial model risk register contains {baseline_findings} findings, "
        f"of which {high} have high severity under the research classification. "
        f"{qualification}",
        "## 2. Financial application and intended use",
        "The intended application is repeated mark-to-model valuation and scenario risk "
        "calculation for European equity calls and puts. A controlled numerical benchmark "
        "isolates approximation risk conditional on the chosen stochastic volatility "
        "specification. Treat pricing, financial sensitivities and stress valuation as "
        "separate use cases. A full valuation process requires observed option quotes, "
        "calibrated market inputs, valuation controls and independent model approval.",
        "## 3. Mathematical model specifications",
        "Under the risk-neutral measure, spot follows geometric diffusion with instantaneous "
        "variance governed by a mean-reverting square-root process. Correlated shocks "
        "drive the spot and variance processes. Heston prices use characteristic-function "
        "Fourier inversion with a Black-Scholes control variate. The deterministic-variance "
        "limit provides an analytical check. Full-truncation Monte Carlo supplies a "
        "separate simulation method. Each approximation predicts call value divided by "
        "spot from relative strike and eight additional financial inputs. Expiry, homogeneity "
        "and put-call parity enter through the pricing representation.",
        "See " + ", ".join(references[:2]) + ".",
        "## 4. Data methodology",
        "Scrambled Latin hypercube designs vary market parameters separately from contract "
        "maturity and relative strike. A market group never crosses a fitting and evaluation "
        "partition. Training uses only the training set, stopping and continuation "
        "selection use development data, and interval calibration uses its own partition. "
        "Holdout observations assess frozen baseline models. Confirmation observations "
        "assess frozen remediation models fitted after baseline findings.",
        _table(
            ["Partition", "Contracts", "Markets", "Bound failures", "Negative Feller fraction"],
            [[str(row.partition), str(row.contracts), str(row.markets), str(row.bound_violations),
              _pct(row.negative_feller_fraction)] for row in quality.itertuples(index=False)],
        ),
        f"Reference data contain {int(quality['contracts'].sum()):,} contracts. "
        f"The generator records {int(quality['nonfinite_values'].sum())} non-finite values "
        f"and {int(quality['duplicate_contract_ids'].sum())} duplicate identifiers. "
        f"See [coverage and quality]({res}/data/quality_summary.csv).",
        "## 5. Assessment of model design",
        "Polynomial ridge regression sets a low-complexity baseline and permits smooth "
        "analytical responses to inputs. Gradient boosted trees add non-linear interactions "
        "but have discontinuous responses to perturbations. Feedforward and residual "
        "networks use smooth activations for derivative calculations. The ensemble "
        "averages three independently seeded feedforward estimates. The constrained "
        "continuation adds penalties for financial relationships and selected Greeks.",
        _table(
            ["Estimation model", "Development MAE / spot", "Parameters", "Fit seconds"],
            [[str(row.model), _num(row.development_mae), _num(row.parameter_count, 0),
              _num(row.fit_seconds, 3)] for row in development.itertuples(index=False)],
        ),
        "Training-only scaling and pre-specified model configurations help preserve "
        "evaluation integrity. The development evidence allows comparison of additional "
        "capacity and regularisation. See the documented market coverage, training curves "
        "and [model specifications](" + docs + "/model_specifications.md).",
        "## 6. Independent benchmark results",
        f"The numerical comparison evaluates {len(numerical)} call/put and time-grid "
        f"combinations. The maximum absolute fixed-rule pricing difference versus adaptive "
        f"integration is {max_quad:.2e} currency units. {interval_count} of "
        f"{len(numerical)} Monte Carlo sampling intervals contain the adaptive Heston "
        "reference. The simulation path count and grid size affect sampling and discretisation "
        "error separately. Correlated observations across option types and grids limit "
        "interpretation of the interval count.",
        ql_text,
        f"![Independent Monte Carlo benchmarks]({res}/figures/numerical_benchmarks.png)",
        "## 7. Valuation accuracy",
        _table(
            ["Candidate", "MAE / spot", "RMSE / spot", "95% MAE interval", "p95 absolute / spot",
             "Signed bias / spot"],
            [[NAMES[name], _pct(accuracy.loc[name, "mae_spot"], 4),
              _pct(accuracy.loc[name, "rmse_spot"]),
              f"[{_pct(accuracy.loc[name, 'mae_spot_ci_low'])}, "
              f"{_pct(accuracy.loc[name, 'mae_spot_ci_high'])}]",
              _pct(accuracy.loc[name, "p95_absolute_spot"]),
              _num(accuracy.loc[name, "mean_signed_spot"])] for name in BASELINE],
        ),
        f"{above_mae_limit} "
        f"of the {len(accuracy)} candidates exceed the predefined MAE limit. "
        f"The largest conditional MAE bucket for {best_label} is "
        f"{conditional['parameter']} {conditional['bucket']} "
        f"({_pct(conditional['mae_spot'])}, {int(conditional['contracts'])} contracts). "
        "The complete conditional table records denominators and signed bias for each "
        "financial range. Parity-derived puts have the same absolute pricing errors.",
        f"![Holdout valuation accuracy]({res}/figures/valuation_accuracy.png)",
        "## 8. Financial consistency",
        _table(
            ["Candidate", "Negative", "Lower bound", "Spot monotonicity",
             "Strike monotonicity", "Strike convexity"],
            [[NAMES[name], *[_pct(financial.loc[name, check]) for check in [
                "nonnegative", "lower_bound", "spot_monotonicity",
                "strike_monotonicity", "strike_convexity",
            ]]] for name in BASELINE],
        ),
        "The table uses material call violation frequencies relative to initial spot. "
        f"The maximum material frequency allowed per relationship is "
        f"{_pct(criteria['financial_consistency']['violation_frequency'])}. "
        "The detailed table records numerical and material frequencies, amounts, "
        "upper bounds, parity, homogeneity and expiry for both option types. "
        "Local perturbations test the pricing surface at selected contracts.",
        f"![Financial consistency]({res}/figures/financial_consistency.png)",
        "## 9. Sensitivity estimation",
        _table(
            ["Candidate", "Delta MAE", "Scaled Gamma MAE", "Vega MAE / spot",
             "Additional hedge loss p95"],
            [[NAMES[name], _num(baseline.loc[name, "delta_mae"]),
              _num(baseline.loc[name, "gamma_mae"]),
              _num(baseline.loc[name, "vega_mae_spot"]),
              _num(baseline.loc[name, "p95_adverse_hedge_loss"], 4)] for name in BASELINE],
        ),
        f"Reference spot-scaled Gamma varies by a mean of at most {ref_gamma.max():.2e} "
        "across the tested finite-difference step sizes. The tree surfaces have "
        "substantial step-size dependence. Neural automatic differentiation uses "
        "float64 arithmetic to control numerical cancellation. Price errors and "
        "sensitivity errors can differ materially at individual contracts. "
        "The hedge loss statistic measures incremental adverse losses in the fixed "
        "instantaneous-scenario grid per long option.",
        f"![Sensitivity errors]({res}/figures/sensitivity_accuracy.png)",
        "## 10. Explainability",
        _table(
            ["Candidate", "Mean absolute SHAP error / spot", "Local sign agreement"],
            [[NAMES[name], _num(shap[name]), _pct(signs[name])] for name in BASELINE],
        ),
        f"Exact interventional SHAP uses a common training background for each candidate "
        f"and Heston. Integrated gradients provide an additional network attribution "
        f"with maximum completeness residual {ig:.2e}. Relative strike, maturity and "
        "variance responses enter the economic interpretation. The local perturbation "
        "test and partial-dependence curves compare actual response direction and "
        "magnitude. Contributions depend on background and intervention choice.",
        f"![Attribution and response comparison]({res}/figures/explainability.png)",
        "## 11. Robustness and stress testing",
        _table(
            ["Candidate", "Scenario passes", "Combined-shock p95 / spot", "Noisy-input MAE / spot"],
            [[NAMES[name], f"{int(baseline.loc[name, 'stress_scenarios_passed'])}/"
              f"{int(baseline.loc[name, 'stress_scenarios'])}",
              _pct(baseline.loc[name, "combined_stress_p95"]),
              _pct(noise.loc[name, "noisy_mae_normalised"])] for name in BASELINE],
        ),
        f"The reference-checked scenarios cover {stress['scenario'].nunique()} "
        "distinct market conditions. The declared-domain classification distinguishes "
        "interpolation, boundary and extrapolation cases. Extreme spot, correlation, "
        "maturity and variance shocks expose larger pricing discrepancies. "
        f"The largest price change under arithmetic promotion is {precision:.2e} of spot. "
        "The full precision, input-noise and seed-specific diagnostics accompany the "
        "stress error table.",
        f"![Stress valuation errors]({res}/figures/stress_accuracy.png)",
        "## 12. Model uncertainty",
        _table(
            ["Interval method", "Contract coverage", "Market coverage", "Mean width / spot"],
            [[str(row.method), _pct(row.contract_coverage), _pct(row.market_group_coverage),
              _pct(row.mean_interval_width_spot)]
             for row in holdout_intervals.itertuples(index=False)],
        ),
        f"Raw disagreement and calibrated error intervals differ. The grouped calibration "
        f"targets {_pct(criteria['uncertainty']['nominal_coverage'])} market-group "
        f"coverage. {len(uncertainty_fail)} calibrated method-scenario combinations fall "
        f"below the operational coverage threshold in this experiment. The holdout "
        f"ensemble disagreement has Spearman association {rank['abs_error_spearman']:.3f} "
        "with realised absolute error. Interval width and the coverage under distribution "
        "shift limit its use as a standalone valuation control.",
        f"![Uncertainty coverage and width]({res}/figures/uncertainty.png)",
        "## 13. Financial materiality",
        f"The fixed book has {int(base_book['positions'].iloc[0])} signed positions with "
        f"underlying gross notional {_num(base_book['gross_underlying_notional'].iloc[0], 2)} "
        "currency units. The report assesses signed and gross errors and exposes cancellation "
        "across long and short contracts.",
        _table(
            ["Candidate", "Base net error", "Base gross abs. error", "Gross cash Delta error",
             "Worst abs. scenario P&L error"],
            [[NAMES[name], _num(base_book.loc[name, "net_valuation_error"], 0),
              _num(base_book.loc[name, "gross_absolute_valuation_error"], 0),
              _num(greek.loc[name, "gross_absolute_exposure_error"], 0),
              _num(baseline.loc[name, "worst_absolute_book_pnl_error"], 0)] for name in BASELINE],
        ),
        "Cash Delta measures first-order currency exposure to a proportional spot change. "
        "Scenario P&L compares the revaluation of fixed positions from the same reference "
        "market. The materiality criterion uses baseline gross underlying notional and "
        "net book discrepancy. Gross position-level errors require separate controls.",
        f"![Fixed-book materiality]({res}/figures/materiality.png)",
        "## 14. Identified model risks and limitations",
        _table(
            ["Finding category", "Open findings"],
            [[str(name), str(count)] for name, count in risk.groupby("category").size().items()],
        ),
        f"The [model risk register]({res}/materiality/model_risk_register.csv) "
        "links findings to measured breaches, financial materiality, severity and mitigations. "
        "Limitations include a conditional Heston reference, synthetic parameter sampling, "
        "discrete stress grids, finite calibration groups and the simplified hypothetical book. "
        f"See [model limitations]({docs}/model_limitations.md).",
        "## 15. Model remediation results",
        "The original residual weights initialise a matched price-only continuation and "
        "a continuation with financial bounds, monotonicity, convexity and derivative "
        "penalties. The confirmation market configurations and stress draws are fresh.",
        _table(
            ["Candidate", "MAE / spot", "Call lower-bound violations", "Delta MAE",
             "Scaled Gamma MAE", "Combined shock p95 / spot", "Failed criteria"],
            [[NAMES[name], _pct(confirmation.loc[name, "mae_spot"], 4),
              _pct(confirmation.loc[name, "lower_bound_frequency"]),
              _num(confirmation.loc[name, "delta_mae"]),
              _num(confirmation.loc[name, "gamma_mae"]),
              _pct(confirmation.loc[name, "combined_stress_p95"]), str(int(status[name]))]
             for name in CONTINUATIONS],
        ),
        f"Price-only continuation MAE is {_pct(control['mae_spot'], 4)}. The constrained "
        f"continuation reduces call lower-bound failures to "
        f"{_pct(revised['lower_bound_frequency'])} "
        f"and Gamma error to {revised['gamma_mae']:.4f}. The result demonstrates the "
        "trade-off between price fitting, local financial reliability and out-of-domain "
        "behaviour. The constrained model's grouped interval coverage and stress decisions "
        "remain separate from the valuation acceptance result.",
        f"At batch size {max_batch:,}, the local median CPU pricing time is "
        f"{batch.loc['heston_reference', 'median_microseconds_per_contract']:.2f} microseconds "
        f"per Heston contract and "
        f"{batch.loc['constrained', 'median_microseconds_per_contract']:.2f} microseconds "
        "per constrained-model contract. These timings include interface overhead and "
        "depend on hardware. The [confirmation decision table]("
        f"{res}/remediation/confirmation_decisions.csv) and "
        f"[updated register]({res}/remediation/remediated_risk_register.csv) retain failures.",
        f"![Independent remediation confirmation]({res}/figures/remediation.png)",
        "## 16. Final assessment",
        "The controlled experiment supports rapid approximate valuation inside parts of the "
        "declared domain. It also identifies material price-bound, curvature, extrapolation "
        "and uncertainty restrictions. Under the predefined acceptance protocol, the "
        "candidates require further validation before unrestricted financial use. "
        "For testing or triage, any proposed use requires explicit bounds, reference-pricing "
        "fallbacks and sensitivity controls. Empirical model validation requires calibrated "
        "market evidence, observed execution conditions and ongoing review.",
        "See " + ", ".join(references[2:]) + ".",
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def save_research_report(
    data: Path, models: Path, remediated: Path, config: Path,
    prior_outputs: Path, results: Path, reports: Path, *, elapsed_seconds: float | None = None,
) -> Path:
    """Verify the numerical evidence, publish compact tables and render the report."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    model_manifest = json.loads((models / "manifest.json").read_text(encoding="utf-8"))
    revised_manifest = json.loads((remediated / "manifest.json").read_text(encoding="utf-8"))
    for path in sorted(config.glob("*.yaml")):
        if manifest["config_sha256"].get(path.name) != file_hash(path):
            raise ValueError(f"Configuration changed after data generation: {path.name}.")
    for name, digest in manifest["data_sha256"].items():
        if file_hash(data / name) != digest:
            raise ValueError(f"Reference data checksum mismatch: {name}.")
    for name, digest in model_manifest["data_hashes"].items():
        if manifest["data_sha256"][f"{name}.csv"] != digest:
            raise ValueError(f"Model inputs differ for {name}.")
    if file_hash(models / "manifest.json") != revised_manifest["baseline_manifest_sha256"]:
        raise ValueError("Remediation artifacts came from different baseline models.")
    for stage in SUMMARY_FILES:
        verify_stage_manifest(
            prior_outputs / stage, data, models, config,
            remediated=remediated if stage == "remediation" else None,
        )

    def publish(source: Path, destination: Path, names: tuple[str, ...]) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(source / f"{name}.csv", destination / f"{name}.csv")

    quantlib = "quantlib_benchmarks.csv" in manifest["data_sha256"]
    data_names = ("quality_summary", "parameter_coverage", "numerical_benchmarks")
    if quantlib:
        data_names = (*data_names, "quantlib_benchmarks")
    else:
        (results / "data/quantlib_benchmarks.csv").unlink(missing_ok=True)
    publish(data, results / "data", data_names)
    publish(models, results / "estimation", ("development_metrics", "training_history"))
    for stage, names in SUMMARY_FILES.items():
        publish(prior_outputs / stage, results / stage, names)

    criteria = load_yaml(config / "validation_criteria.yaml")
    tables = _read_tables(results)
    _summary(tables).to_csv(results / "summary.csv", index=False)
    confirm = _summary(tables, confirmation=True)
    confirm.to_csv(results / "confirmation_summary.csv", index=False)
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    numerical_figure(
        pd.read_csv(results / "data/numerical_benchmarks.csv"),
        figures / "numerical_benchmarks.png",
    )
    valuation_figure(tables["valuation/valuation_accuracy"], criteria,
                     figures / "valuation_accuracy.png")
    consistency_figure(
        tables["valuation/financial_consistency"],
        criteria["financial_consistency"]["violation_frequency"],
        figures / "financial_consistency.png",
    )
    sensitivity_figure(tables["sensitivities/sensitivity_acceptance"],
                       figures / "sensitivity_accuracy.png")
    stress_figure(
        tables["robustness/stress_accuracy"],
        criteria["stress"]["p95_absolute_spot_normalised"], figures / "stress_accuracy.png",
    )
    uncertainty_figure(
        tables["materiality/uncertainty_coverage"],
        criteria["uncertainty"]["minimum_empirical_coverage"], figures / "uncertainty.png",
    )
    materiality_figure(tables["materiality/portfolio_materiality"], figures / "materiality.png")
    attribution_figure(tables["robustness/shap_feature_summary"],
                       tables["robustness/local_response"], figures / "explainability.png")
    remediation_figure(confirm, criteria, figures / "remediation.png")

    reports.mkdir(parents=True, exist_ok=True)
    destination = reports / "model_validation_report.md"
    relative_results = Path(os.path.relpath(results.resolve(), reports.resolve())).as_posix()
    relative_docs = Path(os.path.relpath(Path("docs").resolve(), reports.resolve())).as_posix()
    destination.write_text(
        _report(results, tables, criteria, manifest["profile"], relative_results,
                relative_docs, quantlib),
        encoding="utf-8",
    )

    versions = {}
    for package in ("model-risk-validation", "numpy", "pandas", "scipy", "scikit-learn",
                    "matplotlib", "torch", "QuantLib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    run_manifest = {
        "profile": manifest["profile"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_seconds": elapsed_seconds,
        "python_version": platform.python_version(),
        "system": platform.system(), "architecture": platform.machine(),
        "package_versions": versions,
        "seed_specifications": manifest["seeds"],
        "config_sha256": manifest["config_sha256"],
        "data_manifest_sha256": file_hash(data / "manifest.json"),
        "data_sha256": manifest["data_sha256"],
        "model_manifest_sha256": file_hash(models / "manifest.json"),
        "model_artifact_sha256": model_manifest["artifact_sha256"],
        "remediation_manifest_sha256": file_hash(remediated / "manifest.json"),
        "remediation_artifact_sha256": revised_manifest["artifact_sha256"],
        "stage_manifest_sha256": {
            stage: file_hash(prior_outputs / stage / "manifest.json")
            for stage in SUMMARY_FILES
        },
        "results_sha256": {
            path.relative_to(results).as_posix(): file_hash(path)
            for path in sorted(results.rglob("*"))
            if path.is_file() and path.suffix in (".csv", ".png")
        },
        "report_sha256": file_hash(destination),
    }
    (results / "manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return destination
