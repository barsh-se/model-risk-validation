from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .models import NeuralEnsemble, NeuralPricer, PricingModel, price_options
from .sensitivities import (
    GREEK_FIELDS,
    automatic_greeks,
    double_precision_model,
    finite_difference_greeks,
    reference_prices,
    validation_units,
)


def sensitivity_sample(frame: pd.DataFrame, specification: dict) -> pd.DataFrame:
    """Select a fixed number of contracts in each market group before scoring Greeks."""
    sample = specification["sample"]
    if frame.groupby("market_id").size().min() < sample["contracts_per_market"]:
        raise ValueError("Sensitivity sample exceeds the number of contracts per market.")
    selected = frame.groupby("market_id", group_keys=False).sample(
        n=sample["contracts_per_market"], random_state=sample["seed"]
    )
    return selected.sort_values("contract_id").reset_index(drop=True)


def comparison_metrics(difference: np.ndarray) -> dict[str, float]:
    absolute = np.abs(difference)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "mean_signed": float(difference.mean()),
        "p95_absolute": float(np.quantile(absolute, 0.95)),
        "max_absolute": float(absolute.max()),
    }


def compare_sensitivities(
    reference: pd.DataFrame,
    estimate: pd.DataFrame,
    frame: pd.DataFrame,
    valuation_error: np.ndarray,
) -> pd.DataFrame:
    """Measure sensitivity accuracy and its relation to individual price errors."""
    error = estimate - reference
    scaled_error = validation_units(error, frame["spot"])
    rows = []
    for greek in GREEK_FIELDS:
        raw = error[greek].to_numpy()
        scaled = scaled_error[greek].to_numpy()
        correlation = (
            float(spearmanr(np.abs(valuation_error), np.abs(scaled)).statistic)
            if np.ptp(np.abs(valuation_error)) > 0 and np.ptp(np.abs(scaled)) > 0 else np.nan
        )
        rows.append({
            "greek": greek,
            **comparison_metrics(raw),
            **{f"{name}_validation_units": value
               for name, value in comparison_metrics(scaled).items()},
            "price_greek_abs_error_spearman": correlation,
        })
    return pd.DataFrame(rows)


def _step_comparison(
    reference: pd.DataFrame, estimate: pd.DataFrame, frame: pd.DataFrame, **identity
) -> list[dict]:
    errors = validation_units(estimate - reference, frame["spot"])
    return [
        {**identity, "greek": greek, **comparison_metrics(errors[greek].to_numpy())}
        for greek in GREEK_FIELDS
    ]


def evaluate_sensitivities(
    models: dict[str, PricingModel],
    sample: pd.DataFrame,
    specification: dict,
    criteria: dict,
) -> dict[str, pd.DataFrame]:
    """Compare reference FD, candidate FD and network AD using fixed contracts."""
    steps = specification["finite_differences"]
    multipliers = specification["step_multipliers"]
    metrics, details, convergence, acceptance = [], [], [], []
    limits = {
        "delta": criteria["sensitivities"]["delta_mae"],
        "gamma": criteria["sensitivities"]["spot_scaled_gamma_mae"],
        "vega": criteria["sensitivities"]["vega_per_vol_point_spot_normalised_mae"],
    }
    for side in ("call", "put"):
        reference = finite_difference_greeks(sample, reference_prices, side, steps)
        for multiplier in multipliers:
            if multiplier == 1:
                continue
            refined = finite_difference_greeks(
                sample, reference_prices, side, steps, multiplier
            )
            convergence.extend(_step_comparison(
                reference, refined, sample, model="heston_reference", option_type=side,
                method="reference_fd_vs_nominal_fd", step_multiplier=multiplier,
            ))
        for name, model in models.items():
            smooth = isinstance(model, (NeuralPricer, NeuralEnsemble))
            promoted = double_precision_model(model)

            native_price = partial(price_options, model)
            promoted_price = partial(price_options, promoted)
            nominal_fd = finite_difference_greeks(sample, native_price, side, steps)
            if smooth:
                estimate = automatic_greeks(promoted, sample, side)
                method = "automatic_differentiation_float64"
            else:
                estimate = nominal_fd
                method = "finite_difference"
            errors = (
                price_options(model, sample, side) - sample[f"{side}_price"].to_numpy()
            ) / sample["spot"].to_numpy()
            table = compare_sensitivities(reference, estimate, sample, errors)
            metrics.append(table.assign(model=name, option_type=side, method=method))
            for multiplier in multipliers:
                native = nominal_fd if multiplier == 1 else finite_difference_greeks(
                    sample, native_price, side, steps, multiplier
                )
                convergence.extend(_step_comparison(
                    estimate, native, sample, model=name, option_type=side,
                    method="native_fd_vs_ad" if smooth else "fd_vs_nominal_fd",
                    step_multiplier=multiplier,
                ))
                if smooth:
                    double_fd = finite_difference_greeks(
                        sample, promoted_price, side, steps, multiplier
                    )
                    convergence.extend(_step_comparison(
                        estimate, double_fd, sample, model=name, option_type=side,
                        method="float64_fd_vs_ad", step_multiplier=multiplier,
                    ))
            for greek, limit in limits.items():
                observed = float(table.loc[
                    table["greek"] == greek, "mae_validation_units"
                ].iloc[0])
                acceptance.append({
                    "model": name, "option_type": side, "greek": greek,
                    "observed": observed, "limit": limit, "passed": observed <= limit,
                })
            detail = sample[["market_id", "contract_id", "spot", "strike", "maturity"]].copy()
            for greek in GREEK_FIELDS:
                detail[f"reference_{greek}"] = reference[greek]
                detail[f"model_{greek}"] = estimate[greek]
            details.append(detail.assign(model=name, option_type=side, price_error_spot=errors))

    return {
        "sensitivity_accuracy": pd.concat(metrics, ignore_index=True),
        "greek_predictions": pd.concat(details, ignore_index=True),
        "differentiation_convergence": pd.DataFrame(convergence),
        "sensitivity_acceptance": pd.DataFrame(acceptance),
    }
