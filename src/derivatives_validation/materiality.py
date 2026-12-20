from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from .models import NeuralEnsemble, NeuralPricer, PricingModel, price_options
from .sensitivities import (
    GREEK_FIELDS,
    automatic_greeks,
    double_precision_model,
    finite_difference_greeks,
    reference_prices,
)
from .stress import scenario_frames


def fixed_option_book(frame: pd.DataFrame, specification: dict, seed: int) -> pd.DataFrame:
    """Select positions by identifiers and a fixed signed quantity pattern."""
    groups = np.array(sorted(frame["market_id"].unique()))
    rng = np.random.default_rng(seed)
    n_markets = specification["market_count"]
    per_market = specification["contracts_per_market"]
    quantities, sides = specification["quantities"], specification["option_types"]
    if (
        not 0 < n_markets <= len(groups) or per_market < 1
        or per_market != len(quantities) or per_market != len(sides)
        or set(sides) - {"call", "put"} or specification["contract_multiplier"] <= 0
        or not any(quantities)
    ):
        raise ValueError("Invalid fixed derivative book specification.")
    chosen = sorted(rng.choice(groups, size=n_markets, replace=False))
    rows = []
    for market in chosen:
        contracts = frame.loc[frame["market_id"] == market].sort_values("contract_id")
        if len(contracts) < per_market:
            raise ValueError("Insufficient contracts for the fixed position pattern.")
        indices = np.sort(rng.choice(len(contracts), size=per_market, replace=False))
        positions = contracts.iloc[indices].copy()
        positions["quantity"] = quantities
        positions["option_type"] = sides
        positions["contract_multiplier"] = specification["contract_multiplier"]
        rows.append(positions)
    return pd.concat(rows, ignore_index=True)


def mixed_prices(model: PricingModel, frame: pd.DataFrame) -> np.ndarray:
    if set(frame["option_type"]) - {"call", "put"}:
        raise ValueError("Unknown option type in fixed positions.")
    output = np.empty(len(frame))
    for side in ("call", "put"):
        mask = frame["option_type"].to_numpy() == side
        if mask.any():
            output[mask] = price_options(model, frame.loc[mask], side)
    return output


def mixed_reference(frame: pd.DataFrame) -> np.ndarray:
    return np.where(
        frame["option_type"] == "call", frame["call_price"], frame["put_price"]
    )


def _mixed_greeks(
    model: PricingModel | None, frame: pd.DataFrame, steps: dict
) -> pd.DataFrame:
    groups = []
    for side in ("call", "put"):
        subset = frame.loc[frame["option_type"] == side]
        if subset.empty:
            continue
        if model is None:
            greek = finite_difference_greeks(subset, reference_prices, side, steps)
        elif isinstance(model, (NeuralPricer, NeuralEnsemble)):
            greek = automatic_greeks(double_precision_model(model), subset, side)
        else:
            greek = finite_difference_greeks(
                subset, partial(price_options, model), side, steps
            )
        groups.append(greek)
    return pd.concat(groups).reindex(frame.index)


def _cash_greeks(greeks: pd.DataFrame, spot: pd.Series, units: pd.Series) -> pd.DataFrame:
    """Express spot sensitivities under common proportional spot shocks."""
    cash = greeks.copy()
    cash["delta"] *= spot
    cash["gamma"] *= spot**2
    return cash.mul(units, axis=0)


def evaluate_materiality(
    models: dict[str, PricingModel],
    book: pd.DataFrame,
    stress_specification: dict,
    sensitivity_specification: dict,
    criteria: dict,
) -> dict[str, pd.DataFrame]:
    """Measure signed and gross model errors for static positions and market scenarios."""
    units = book["quantity"] * book["contract_multiplier"]
    gross_notional = float((units.abs() * book["spot"]).sum())
    specifications = {
        **stress_specification,
        "scenarios": [{"name": "book_base"}, *stress_specification["scenarios"][1:]],
    }
    scenarios = scenario_frames(book, specifications)
    base = scenarios[0]
    reference = mixed_reference(base)
    reference_greeks = _cash_greeks(
        _mixed_greeks(None, base, sensitivity_specification["finite_differences"]),
        base["spot"], units,
    )
    positions, summaries, exposures, exposure_details = [], [], [], []
    threshold = criteria["materiality"]["aggregate_valuation_error_over_gross_notional"]
    for name, model in models.items():
        baseline = mixed_prices(model, base)
        estimated_greeks = _cash_greeks(
            _mixed_greeks(model, base, sensitivity_specification["finite_differences"]),
            base["spot"], units,
        )
        for greek in GREEK_FIELDS:
            difference = estimated_greeks[greek] - reference_greeks[greek]
            exposures.append({
                "model": name, "greek": greek,
                "reference_exposure": reference_greeks[greek].sum(),
                "model_exposure": estimated_greeks[greek].sum(),
                "signed_exposure_error": difference.sum(),
                "gross_absolute_exposure_error": difference.abs().sum(),
                "signed_error_over_gross_notional": difference.sum() / gross_notional,
            })
            detail = book[["market_id", "contract_id", "option_type", "quantity"]].assign(
                model=name, greek=greek, reference_exposure=reference_greeks[greek],
                model_exposure=estimated_greeks[greek], exposure_error=difference,
            )
            exposure_details.append(detail)
        for stressed in scenarios:
            scenario = stressed["scenario"].iloc[0]
            true = mixed_reference(stressed)
            estimated = mixed_prices(model, stressed)
            position_error = units.to_numpy() * (estimated - true)
            reference_pnl = units.to_numpy() * (true - reference)
            model_pnl = units.to_numpy() * (estimated - baseline)
            pnl_error = model_pnl - reference_pnl
            gross_absolute = float(np.abs(position_error).sum())
            net = float(position_error.sum())
            summaries.append({
                "model": name, "scenario": scenario, "positions": len(book),
                "gross_underlying_notional": gross_notional,
                "reference_book_value": float((units * true).sum()),
                "model_book_value": float((units * estimated).sum()),
                "net_valuation_error": net,
                "gross_absolute_valuation_error": gross_absolute,
                "cancellation_fraction": 1 - abs(net) / gross_absolute if gross_absolute else 0,
                "absolute_net_error_over_notional": abs(net) / gross_notional,
                "gross_error_over_notional": gross_absolute / gross_notional,
                "reference_scenario_pnl": float(reference_pnl.sum()),
                "model_scenario_pnl": float(model_pnl.sum()),
                "net_scenario_pnl_error": float(pnl_error.sum()),
                "gross_absolute_scenario_pnl_error": float(np.abs(pnl_error).sum()),
                "passed_valuation_materiality": abs(net) / gross_notional <= threshold,
            })
            positions.append(book[[
                "market_id", "contract_id", "option_type", "quantity", "contract_multiplier"
            ]].assign(
                model=name, scenario=scenario, reference_price=true, model_price=estimated,
                valuation_error=position_error, reference_pnl=reference_pnl,
                model_pnl=model_pnl, scenario_pnl_error=pnl_error,
            ))
    return {
        "fixed_positions": book[[
            "market_id", "contract_id", "option_type", "spot", "strike", "maturity",
            "quantity", "contract_multiplier",
        ]],
        "portfolio_materiality": pd.DataFrame(summaries),
        "position_materiality": pd.concat(positions, ignore_index=True),
        "aggregate_greeks": pd.DataFrame(exposures),
        "position_greeks": pd.concat(exposure_details, ignore_index=True),
    }
