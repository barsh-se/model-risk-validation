from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import OptionType
from .models import PricingModel, price_options


def pricing_errors(
    model: PricingModel, frame: pd.DataFrame, option_type: OptionType
) -> pd.DataFrame:
    """Contract-level signed and absolute valuation errors in currency and spot units."""
    reference = frame[f"{option_type}_price"].to_numpy()
    predicted = price_options(model, frame, option_type)
    if not np.isfinite(predicted).all():
        raise ArithmeticError("A model returned non-finite prices during valuation validation.")
    error = predicted - reference
    result = frame[["market_id", "contract_id"]].copy()
    result["reference"] = reference
    result["predicted"] = predicted
    result["error"] = error
    result["error_spot"] = error / frame["spot"].to_numpy()
    return result


def error_statistics(errors: pd.DataFrame) -> dict:
    """Valuation error distribution and systematic bias in both unit systems."""
    metrics = {
        "contracts": len(errors),
        "markets": errors["market_id"].nunique(),
    }
    for field, suffix in (("error", ""), ("error_spot", "_spot")):
        values = errors[field].to_numpy()
        absolute = np.abs(values)
        metrics.update({
            f"mae{suffix}": float(absolute.mean()),
            f"rmse{suffix}": float(np.sqrt(np.mean(values**2))),
            f"median_absolute{suffix}": float(np.median(absolute)),
            f"max_absolute{suffix}": float(absolute.max()),
            f"mean_signed{suffix}": float(values.mean()),
            f"p95_absolute{suffix}": float(np.quantile(absolute, 0.95)),
            f"p99_absolute{suffix}": float(np.quantile(absolute, 0.99)),
        })
    return metrics


def clustered_error_intervals(
    errors: pd.DataFrame, replicates: int, seed: int, confidence_level: float
) -> dict:
    """Percentile bootstrap intervals that preserve complete market clusters."""
    if replicates < 2 or not 0 < confidence_level < 1:
        raise ValueError("Invalid bootstrap replicate count or confidence level.")
    group_index, groups = pd.factorize(errors["market_id"], sort=True)
    count = np.bincount(group_index)
    if len(groups) < 2:
        raise ValueError("Bootstrap inference requires multiple independent market groups.")
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(groups), size=(replicates, len(groups)))
    sample_sizes = count[samples].sum(axis=1)
    tail = (1 - confidence_level) / 2
    output = {}
    for field, suffix in (("error", ""), ("error_spot", "_spot")):
        values = errors[field].to_numpy()
        for metric, transform in (
            ("mae", np.abs(values)), ("rmse", values**2), ("mean_signed", values),
        ):
            group_totals = np.bincount(group_index, weights=transform)
            draws = group_totals[samples].sum(axis=1) / sample_sizes
            if metric == "rmse":
                draws = np.sqrt(draws)
            low, high = np.quantile(draws, [tail, 1 - tail])
            output[f"{metric}{suffix}_ci_low"] = float(low)
            output[f"{metric}{suffix}_ci_high"] = float(high)
    return output


def conditional_errors(
    frame: pd.DataFrame, errors: pd.DataFrame, bins: dict[str, list[float]]
) -> pd.DataFrame:
    """Compare signed and absolute errors within fixed financial parameter buckets."""
    if len(frame) != len(errors):
        raise ValueError("Financial parameters and valuation errors must align.")
    parameters = frame.reset_index(drop=True).copy()
    parameters["initial_volatility"] = np.sqrt(parameters["initial_variance"])
    parameters["long_run_volatility"] = np.sqrt(parameters["long_run_variance"])
    rows = []
    aligned = errors.reset_index(drop=True)
    for name, boundaries in bins.items():
        categories = pd.cut(parameters[name], boundaries, include_lowest=True)
        if categories.isna().any():
            raise ValueError(f"Conditional bins do not cover {name}.")
        for category, indices in categories.groupby(categories, observed=True).groups.items():
            block = aligned.loc[indices]
            rows.append({"parameter": name, "bucket": str(category), **error_statistics(block)})
    regimes = np.where(parameters["feller_margin"] < 0, "negative", "nonnegative")
    for regime in sorted(set(regimes)):
        block = aligned.loc[regimes == regime]
        rows.append({"parameter": "feller_margin", "bucket": regime, **error_statistics(block)})
    return pd.DataFrame(rows)


def financial_violations(
    model: PricingModel, frame: pd.DataFrame, option_type: OptionType, design: dict
) -> pd.DataFrame:
    """Controlled perturbations with other financial parameters held fixed.

    A positive value represents a violation in currency units. The caller
    reports both numerical and economically material tolerances relative to spot.
    """
    base = price_options(model, frame, option_type)
    spot = frame["spot"].to_numpy()
    strike = frame["strike"].to_numpy()
    maturity = frame["maturity"].to_numpy()
    prepaid = spot * np.exp(-frame["dividend"].to_numpy() * maturity)
    strike_pv = strike * np.exp(-frame["rate"].to_numpy() * maturity)
    call = option_type == "call"
    lower = np.maximum(prepaid - strike_pv if call else strike_pv - prepaid, 0)
    upper = prepaid if call else strike_pv
    spot_step = design["spot_fraction"]
    strike_step = design["strike_fraction"]
    scale = design["homogeneity_scale"]
    if not 0 < spot_step < 1 or not 0 < strike_step < 1 or scale <= 0:
        raise ValueError("Invalid financial perturbation settings.")

    spot_down = price_options(model, frame.assign(spot=spot * (1 - spot_step)), option_type)
    spot_up = price_options(model, frame.assign(spot=spot * (1 + spot_step)), option_type)
    strike_down = price_options(model, frame.assign(strike=strike * (1 - strike_step)), option_type)
    strike_up = price_options(model, frame.assign(strike=strike * (1 + strike_step)), option_type)
    scaled = price_options(
        model, frame.assign(spot=spot * scale, strike=strike * scale), option_type
    )
    expired = price_options(model, frame.assign(maturity=0.0), option_type)
    other = price_options(model, frame, "put" if call else "call")
    sign = 1 if call else -1
    parity_error = sign * (base - other) - (prepaid - strike_pv)
    payoff = np.maximum(sign * (spot - strike), 0)

    violations = {
        "nonnegative": -base,
        "lower_bound": lower - base,
        "upper_bound": base - upper,
        "spot_monotonicity": np.maximum(sign * (spot_down - base), sign * (base - spot_up)),
        "strike_monotonicity": np.maximum(sign * (base - strike_down), sign * (strike_up - base)),
        "strike_convexity": 2 * base - strike_down - strike_up,
        "homogeneity": np.abs(scaled / scale - base),
        "put_call_parity": np.abs(parity_error),
        "expiration": np.abs(expired - payoff),
    }
    output = pd.DataFrame(
        {name: np.maximum(values, 0) for name, values in violations.items()}, index=frame.index
    )
    if not np.isfinite(output.to_numpy()).all():
        raise ArithmeticError("Non-finite prices encountered during a financial perturbation.")
    return output


def consistency_summary(
    violations: pd.DataFrame, spot: pd.Series, numerical: float, material: float
) -> pd.DataFrame:
    """Report frequency and magnitude of financial inconsistency."""
    if not 0 <= numerical <= material:
        raise ValueError("Material tolerance must exceed the numerical tolerance.")
    normalised = violations.div(spot.to_numpy(), axis=0)
    rows = []
    for check in violations.columns:
        values = normalised[check]
        rows.append(
            {
                "check": check, "contracts": len(values),
                "violation_count": int((values > numerical).sum()),
                "violation_frequency": float((values > numerical).mean()),
                "material_count": int((values > material).sum()),
                "material_frequency": float((values > material).mean()),
                "max_violation_currency": float(violations[check].max()),
                "max_violation_spot": float(values.max()),
                "mean_violation_spot": float(values.mean()),
            }
        )
    return pd.DataFrame(rows)


def acceptance_results(
    accuracy: pd.DataFrame, consistency: pd.DataFrame, criteria: dict
) -> pd.DataFrame:
    """Apply frozen criteria individually, retaining every failed metric."""
    rows = []
    thresholds = criteria["valuation"]
    frequency_limit = criteria["financial_consistency"]["violation_frequency"]
    metrics = {
        "mae_spot": thresholds["mean_absolute_spot_normalised"],
        "p95_absolute_spot": thresholds["p95_absolute_spot_normalised"],
        "absolute_mean_signed_spot": thresholds["absolute_signed_mean_spot_normalised"],
    }
    for _, entry in accuracy.iterrows():
        for metric, limit in metrics.items():
            observed = (
                abs(entry["mean_signed_spot"])
                if metric == "absolute_mean_signed_spot" else entry[metric]
            )
            rows.append({
                "model": entry["model"], "option_type": entry["option_type"],
                "criterion": metric, "observed": observed, "limit": limit,
                "passed": observed <= limit,
            })
    for _, entry in consistency.iterrows():
        value = entry["material_frequency"]
        rows.append({
            "model": entry["model"], "option_type": entry["option_type"],
            "criterion": f"{entry['check']}_material_frequency", "observed": value,
            "limit": frequency_limit, "passed": value <= frequency_limit,
        })
    return pd.DataFrame(rows)


def evaluate_valuation(
    models: dict[str, PricingModel], frame: pd.DataFrame, design: dict, criteria: dict
) -> dict[str, pd.DataFrame]:
    """Evaluate frozen candidates and preserve contract-level evidence."""
    accuracy, conditional, consistency, predictions = [], [], [], []
    perturbations = design["financial_perturbations"]
    for name, model in models.items():
        for option_type in ("call", "put"):
            errors = pricing_errors(model, frame, option_type)
            identity = {"model": name, "option_type": option_type}
            accuracy.append({
                **identity, **error_statistics(errors),
                **clustered_error_intervals(errors, **design["bootstrap"]),
            })
            conditional.append(
                conditional_errors(frame, errors, design["conditional_bins"]).assign(**identity)
            )
            violations = financial_violations(model, frame, option_type, perturbations)
            consistency.append(
                consistency_summary(
                    violations, frame["spot"], perturbations["numerical_tolerance"],
                    criteria["financial_consistency"]["price_violation_spot_normalised"],
                ).assign(**identity)
            )
            predictions.append(errors.assign(**identity))
    accuracy_table = pd.DataFrame(accuracy)
    consistency_table = pd.concat(consistency, ignore_index=True)
    return {
        "valuation_accuracy": accuracy_table,
        "conditional_performance": pd.concat(conditional, ignore_index=True),
        "financial_consistency": consistency_table,
        "valuation_predictions": pd.concat(predictions, ignore_index=True),
        "valuation_acceptance": acceptance_results(accuracy_table, consistency_table, criteria),
    }
