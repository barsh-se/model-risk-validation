from __future__ import annotations

import numpy as np
import pandas as pd

from .models import PricingModel, price_options
from .uncertainty import calibrate_group_error, coverage_statistics


def candidate_intervals(
    models: dict[str, PricingModel], calibration: pd.DataFrame,
    evaluations: list[tuple[str, pd.DataFrame]], criteria: dict, bootstrap: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare constant-width grouped calibration for each remediation candidate."""
    nominal = criteria["uncertainty"]["nominal_coverage"]
    minimum = criteria["uncertainty"]["minimum_empirical_coverage"]
    calibration_rows, coverage = [], []
    for name, model in models.items():
        errors = np.abs(
            price_options(model, calibration) - calibration["call_price"].to_numpy()
        ) / calibration["spot"].to_numpy()
        fit = calibrate_group_error(
            errors, np.ones(len(errors)), calibration["market_id"], nominal
        )
        calibration_rows.append({
            "model": name, "half_width_spot": fit.multiplier,
            "calibration_markets": fit.market_count, "nominal_coverage": nominal,
        })
        for scenario, frame in evaluations:
            error = np.abs(
                price_options(model, frame) - frame["call_price"].to_numpy()
            ) / frame["spot"].to_numpy()
            stats = coverage_statistics(
                error <= fit.multiplier, frame["market_id"],
                np.full(len(frame), fit.multiplier), bootstrap["replicates"], bootstrap["seed"],
            )
            coverage.append({
                "model": name, "scenario": scenario, **stats,
                "passed": stats["market_group_coverage"] >= minimum
                and stats["contract_coverage"] >= minimum,
            })
    return pd.DataFrame(calibration_rows), pd.DataFrame(coverage)


def confirmation_decisions(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count failed acceptance criteria by candidate and financial application."""
    valuation = tables["valuation_acceptance"].copy()
    valuation["category"] = np.where(
        valuation["criterion"].str.endswith("_material_frequency"),
        "financial_consistency", "valuation",
    )
    sensitivity = tables["sensitivity_acceptance"].assign(category="sensitivities")
    stress = tables["stress_accuracy"].query("regime == 'all'").rename(
        columns={"passed_stress_p95": "passed"}
    ).assign(category="stress")
    uncertainty = tables["confirmation_interval_coverage"].assign(category="uncertainty")
    materiality = tables["portfolio_materiality"].rename(
        columns={"passed_valuation_materiality": "passed"}
    ).assign(category="materiality")
    combined = pd.concat([
        block[["model", "category", "passed"]]
        for block in (valuation, sensitivity, stress, uncertainty, materiality)
    ], ignore_index=True)
    decisions = combined.groupby(["model", "category"])["passed"].agg(["sum", "count"])
    decisions = decisions.rename(columns={"sum": "passed_count", "count": "criteria_count"})
    decisions["failed_count"] = decisions["criteria_count"] - decisions["passed_count"]
    decisions["category_passed"] = decisions["failed_count"] == 0
    return decisions.reset_index()


def remediation_status(register: pd.DataFrame, decisions: pd.DataFrame) -> pd.DataFrame:
    """Update baseline findings using matched, independent confirmation evidence."""
    output = register.copy()
    output["confirmation_baseline_failures"] = np.nan
    output["confirmation_constrained_failures"] = np.nan
    output["confirmation_evidence"] = ""
    indexed = decisions.set_index(["model", "category"])
    for index, finding in output.loc[output["model"] == "residual"].iterrows():
        category = finding["category"]
        if ("residual", category) not in indexed.index:
            continue
        original = indexed.loc[("residual", category)]
        revised = indexed.loc[("constrained", category)]
        before, after = int(original["failed_count"]), int(revised["failed_count"])
        output.loc[index, "confirmation_baseline_failures"] = before
        output.loc[index, "confirmation_constrained_failures"] = after
        output.loc[index, "confirmation_evidence"] = (
            f"Original failed {before}/{original['criteria_count']} criteria. "
            f"Constrained failed {after}/{revised['criteria_count']}."
        )
        if after == 0:
            output.loc[index, "remediation_status"] = "criterion met on confirmation"
        elif after < before:
            output.loc[index, "remediation_status"] = "partially mitigated on confirmation"
        else:
            output.loc[index, "remediation_status"] = "open after confirmation"
    return output
