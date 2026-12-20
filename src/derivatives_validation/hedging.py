from __future__ import annotations

import numpy as np
import pandas as pd

from .sensitivities import reference_prices


def delta_hedging_experiment(
    sample: pd.DataFrame, greek_predictions: pd.DataFrame, spot_shocks: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reprice a long option under spot shocks and compare fixed delta hedges."""
    if not spot_shocks or any(shock <= -1 for shock in spot_shocks):
        raise ValueError("At least one shock with positive shocked spot is required.")
    scenarios = []
    for side in ("call", "put"):
        base = reference_prices(sample, side)
        side_predictions = greek_predictions.loc[greek_predictions["option_type"] == side]
        for shock in spot_shocks:
            change = sample["spot"].to_numpy() * shock
            shocked = sample.assign(spot=sample["spot"] + change)
            option_pnl = reference_prices(shocked, side) - base
            scenario = side_predictions.merge(
                sample[["contract_id"]].assign(spot_change=change, option_pnl=option_pnl),
                on="contract_id", validate="many_to_one",
            )
            keep = [
                "market_id", "contract_id", "spot", "model", "option_type",
                "reference_delta", "model_delta", "spot_change", "option_pnl",
            ]
            scenario = scenario[keep].assign(spot_shock=shock)
            scenario["reference_hedged_pnl"] = (
                scenario["option_pnl"] - scenario["reference_delta"] * scenario["spot_change"]
            )
            scenario["model_hedged_pnl"] = (
                scenario["option_pnl"] - scenario["model_delta"] * scenario["spot_change"]
            )
            scenario["incremental_pnl"] = (
                scenario["model_hedged_pnl"] - scenario["reference_hedged_pnl"]
            )
            scenario["incremental_loss"] = -scenario["incremental_pnl"]
            scenarios.append(scenario)
    detail = pd.concat(scenarios, ignore_index=True)
    rows = []
    for (model, side), group in detail.groupby(["model", "option_type"], sort=True):
        loss = group["incremental_loss"].to_numpy()
        threshold = float(np.quantile(loss, 0.95))
        rows.append({
            "model": model, "option_type": side, "scenario_contracts": len(group),
            "mean_absolute_incremental_pnl": float(np.abs(loss).mean()),
            "p95_adverse_incremental_loss": threshold,
            "tail_mean_incremental_loss": float(loss[loss >= threshold].mean()),
            "maximum_incremental_loss": float(loss.max()),
        })
    return detail, pd.DataFrame(rows)
