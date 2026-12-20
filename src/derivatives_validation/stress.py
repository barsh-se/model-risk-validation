from __future__ import annotations

from dataclasses import fields

import numpy as np
import pandas as pd

from .contracts import EuropeanOption
from .market import MarketState
from .models import NeuralEnsemble, PricingModel, price_options, pricing_inputs
from .pricing import heston_price
from .sensitivities import PHYSICAL_FIELDS, double_precision_model, reference_prices
from .validation import (
    consistency_summary,
    error_statistics,
    financial_violations,
    pricing_errors,
)

MARKET_NAMES = [field.name for field in fields(MarketState)]


def parameter_regime(frame: pd.DataFrame, bounds: dict, boundary_fraction: float) -> np.ndarray:
    """Classify against declared training bounds, independent of model predictions."""
    if not 0 < boundary_fraction < 0.5:
        raise ValueError("Boundary fraction must lie between zero and one half.")
    inputs = frame.assign(strike_over_spot=frame["strike"] / frame["spot"])
    names = list(bounds)
    limits = np.asarray([bounds[name] for name in names], dtype=float)
    relative = (inputs[names].to_numpy(dtype=float) - limits[:, 0]) / (
        limits[:, 1] - limits[:, 0]
    )
    outside = ((relative < -1e-12) | (relative > 1 + 1e-12)).any(axis=1)
    boundary = ((relative <= boundary_fraction) | (relative >= 1 - boundary_fraction)).any(1)
    return np.where(outside, "extrapolation", np.where(boundary, "boundary", "interpolation"))


def _validate_market_inputs(frame: pd.DataFrame) -> None:
    for row in frame[MARKET_NAMES + ["strike", "maturity"]].itertuples(index=False, name=None):
        MarketState(*row[:-2])
        EuropeanOption(*row[-2:])


def apply_scenario(base: pd.DataFrame, scenario: dict) -> pd.DataFrame:
    """Bump only declared financial inputs and recompute strike-to-spot ratios."""
    shocked = base.copy()
    allowed = set(PHYSICAL_FIELDS) | {"strike_over_spot"}
    for key in ("multiply", "add", "set"):
        for name, value in scenario.get(key, {}).items():
            if name not in allowed:
                raise ValueError(f"Unknown stress parameter: {name}.")
            if name == "strike_over_spot":
                current = shocked["strike"] / shocked["spot"]
                ratio = current * value if key == "multiply" else (
                    current + value if key == "add" else value
                )
                shocked["strike"] = shocked["spot"] * ratio
            elif key == "multiply":
                shocked[name] = shocked[name] * value
            elif key == "add":
                shocked[name] = shocked[name] + value
            else:
                shocked[name] = value
    shocked["strike_over_spot"] = shocked["strike"] / shocked["spot"]
    shocked["feller_margin"] = (
        2 * shocked["mean_reversion"] * shocked["long_run_variance"]
        - shocked["vol_of_variance"]**2
    )
    _validate_market_inputs(shocked)
    return shocked.assign(scenario=scenario["name"])


def stressed_reference(frame: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """Refine the Fourier rule and escalate discrepant contracts to adaptive integration."""
    standard = reference_prices(frame, "call")
    refined = reference_prices(frame, "call", order=2048, cutoff=2000)
    spot = frame["spot"].to_numpy()
    strike = frame["strike"].to_numpy()
    maturity = frame["maturity"].to_numpy()
    prepaid = spot * np.exp(-frame["dividend"].to_numpy() * maturity)
    strike_pv = strike * np.exp(-frame["rate"].to_numpy() * maturity)
    lower = np.maximum(prepaid - strike_pv, 0)
    disagreement = np.abs(refined - standard) / spot
    fallback = (
        (disagreement > tolerance)
        | ((lower - refined) / spot > tolerance)
        | ((refined - prepaid) / spot > tolerance)
    )
    final = refined.copy()
    for position in np.flatnonzero(fallback):
        row = frame.iloc[position]
        market = MarketState(**{name: row[name] for name in MARKET_NAMES})
        option = EuropeanOption(row["strike"], row["maturity"])
        final[position] = heston_price(option, market, adaptive=True)
    violation = np.maximum.reduce((lower - final, final - prepaid, np.zeros(len(frame)))) / spot
    if not np.isfinite(final).all() or (violation > tolerance).any():
        raise ArithmeticError("Refined stress references violate the numerical pricing tolerance.")
    output = frame.assign(
        call_price=final, put_price=final - prepaid + strike_pv, normalised_call=final / spot,
        reference_rule_difference=disagreement, reference_adaptive_fallback=fallback,
    )
    return output


def noisy_inputs(frame: pd.DataFrame, noise: dict) -> pd.DataFrame:
    """Simulate measurement error, preserving the true market reference labels separately."""
    rng = np.random.default_rng(noise["seed"])
    out = frame.copy()
    for name, std in noise["relative_std"].items():
        out[name] *= 1 + rng.normal(0, std, len(out))
    for name, std in noise["absolute_std"].items():
        out[name] += rng.normal(0, std, len(out))
    out["maturity"] = out["maturity"].clip(lower=0)
    out["correlation"] = out["correlation"].clip(-1, 1)
    out["strike_over_spot"] = out["strike"] / out["spot"]
    out["feller_margin"] = 2 * out["mean_reversion"] * out["long_run_variance"] - (
        out["vol_of_variance"]**2
    )
    _validate_market_inputs(out)
    return out


def scenario_frames(base: pd.DataFrame, specification: dict) -> list[pd.DataFrame]:
    """Construct the configured, reference-checked scenario surfaces."""
    tolerance = specification["quadrature_tolerance_spot"]
    return [
        stressed_reference(apply_scenario(base, entry), tolerance)
        for entry in specification["scenarios"]
    ]


def evaluate_stress(
    models: dict[str, PricingModel],
    base: pd.DataFrame,
    bounds: dict,
    specification: dict,
    design: dict,
    criteria: dict,
) -> dict[str, pd.DataFrame]:
    """Evaluate scenario, domain shift, input noise, precision and seed stability."""
    accuracy, consistency, precision, seeds, predictions, reference_rows = [], [], [], [], [], []
    promoted = {name: double_precision_model(model) for name, model in models.items()}
    tolerance = specification["quadrature_tolerance_spot"]
    stressed = scenario_frames(base, specification)
    true_base = stressed[0]
    noisy = noisy_inputs(true_base, specification["input_noise"])
    corrupted_reference = stressed_reference(noisy, tolerance)

    noise_rows = []
    for name, model in models.items():
        for side in ("call", "put"):
            clean_prediction = price_options(model, true_base, side)
            noisy_prediction = price_options(model, noisy, side)
            true_price = true_base[f"{side}_price"].to_numpy()
            noisy_reference = corrupted_reference[f"{side}_price"].to_numpy()
            spot = true_base["spot"].to_numpy()
            clean_error = np.abs(clean_prediction - true_price)
            noisy_error = np.abs(noisy_prediction - true_price)
            noise_rows.append({
                "model": name, "option_type": side,
                "clean_mae_currency": float(clean_error.mean()),
                "noisy_mae_currency": float(noisy_error.mean()),
                "mean_absolute_prediction_shift_spot": float(
                    np.mean(np.abs(noisy_prediction - clean_prediction) / spot)
                ),
                "mean_absolute_reference_input_shift_spot": float(
                    np.mean(np.abs(noisy_reference - true_price) / spot)
                ),
                "clean_mae_normalised": float(np.mean(clean_error / spot)),
                "noisy_mae_normalised": float(np.mean(noisy_error / spot)),
                "noisy_p95_absolute_spot": float(np.quantile(noisy_error / spot, 0.95)),
            })

    for frame in stressed:
        scenario = frame["scenario"].iloc[0]
        regime = parameter_regime(frame, bounds, specification["boundary_fraction"])
        reference_rows.append({
            "scenario": scenario, "contracts": len(frame),
            "max_reference_rule_difference": frame["reference_rule_difference"].max(),
            "adaptive_fallbacks": int(frame["reference_adaptive_fallback"].sum()),
            **{f"{label}_contracts": int((regime == label).sum())
               for label in ("interpolation", "boundary", "extrapolation")},
        })
        rounded = frame.copy()
        physical = list(PHYSICAL_FIELDS)
        rounded[physical] = frame[physical].astype("float32").astype(float)
        for name, model in models.items():
            for side in ("call", "put"):
                errors = pricing_errors(model, frame, side)
                identity = {"scenario": scenario, "model": name, "option_type": side}
                spot = frame["spot"].to_numpy()
                for label in ("all", *sorted(set(regime))):
                    subset = errors if label == "all" else errors.loc[regime == label]
                    row = error_statistics(subset)
                    accuracy.append({
                        **identity, "regime": label, **row,
                        "passed_stress_p95": row["p95_absolute_spot"]
                        <= criteria["stress"]["p95_absolute_spot_normalised"],
                    })
                predictions.append(errors.assign(**identity, regime=regime))
                violations = financial_violations(
                    model, frame, side, design["financial_perturbations"]
                )
                consistency.append(consistency_summary(
                    violations, frame["spot"],
                    design["financial_perturbations"]["numerical_tolerance"],
                    criteria["financial_consistency"]["price_violation_spot_normalised"],
                ).assign(**identity))
                original = errors["predicted"].to_numpy()
                input_shift = np.abs(price_options(model, rounded, side) - original) / spot
                arithmetic_shift = (
                    np.abs(price_options(promoted[name], frame, side) - original) / spot
                )
                precision.append({
                    **identity,
                    "input_rounding_mae_spot": float(input_shift.mean()),
                    "input_rounding_max_spot": float(input_shift.max()),
                    "arithmetic_precision_mae_spot": float(arithmetic_shift.mean()),
                    "arithmetic_precision_max_spot": float(arithmetic_shift.max()),
                    "arithmetic_promotion_applicable": promoted[name] is not model,
                })
            if isinstance(model, NeuralEnsemble):
                member_values = model.member_predictions(pricing_inputs(frame))
                target = frame["normalised_call"].to_numpy()
                deviation = member_values.std(axis=0, ddof=1)
                for member_index, values in enumerate(member_values):
                    seeds.append({
                        "scenario": scenario, "member_index": member_index,
                        "mae_spot": float(np.mean(np.abs(values - target))),
                        "mean_seed_disagreement_spot": float(deviation.mean()),
                        "p95_seed_disagreement_spot": float(np.quantile(deviation, 0.95)),
                    })

    return {
        "stress_accuracy": pd.DataFrame(accuracy),
        "stress_consistency": pd.concat(consistency, ignore_index=True),
        "stress_predictions": pd.concat(predictions, ignore_index=True),
        "stress_reference_checks": pd.DataFrame(reference_rows),
        "precision_stability": pd.DataFrame(precision),
        "stress_seed_stability": pd.DataFrame(seeds),
        "input_noise": pd.DataFrame(noise_rows),
    }
