from __future__ import annotations

import copy
from collections.abc import Callable
from math import exp, log, sqrt

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from scipy.special import ndtr
from scipy.stats import norm

from .contracts import EuropeanOption, OptionType
from .market import MarketState
from .models import NeuralEnsemble, NeuralPricer, PricingModel
from .pricing import heston_price

PHYSICAL_FIELDS = (
    "spot", "strike", "maturity", "rate", "dividend", "initial_variance",
    "long_run_variance", "mean_reversion", "vol_of_variance", "correlation",
)
GREEK_FIELDS = (
    "delta", "gamma", "vega", "theta", "rho", "dividend_rho",
    "long_run_vega", "mean_reversion", "vol_of_variance", "correlation",
)
PriceFunction = Callable[[pd.DataFrame, OptionType], NDArray[np.float64]]


def reference_prices(
    frame: pd.DataFrame, option_type: OptionType, order: int = 1024, cutoff: float = 1000
) -> NDArray[np.float64]:
    """Refined Heston quadrature for arbitrary bumped physical inputs."""
    values = frame.loc[:, PHYSICAL_FIELDS].to_numpy(dtype=float)
    return np.array([
        heston_price(
            EuropeanOption(strike, maturity, option_type),
            MarketState(spot, rate, dividend, v0, long_run, kappa, xi, correlation),
            order, cutoff,
        )
        for spot, strike, maturity, rate, dividend, v0, long_run, kappa, xi, correlation in values
    ])


def black_scholes_greeks(option: EuropeanOption, market: MarketState) -> dict[str, float]:
    """Analytical Greeks at strictly positive maturity and initial volatility."""
    t, s, k = option.maturity, market.spot, option.strike
    sigma = sqrt(market.initial_variance)
    if t <= 0 or sigma <= 0:
        raise ValueError("Analytical Greeks require positive maturity and volatility.")
    r, q = market.rate, market.dividend
    forward = market.forward(t)
    d1 = log(forward / k) / (sigma * sqrt(t)) + 0.5 * sigma * sqrt(t)
    d2 = d1 - sigma * sqrt(t)
    sign = 1 if option.option_type == "call" else -1
    df, dq = exp(-r * t), exp(-q * t)
    density = norm.pdf(d1)
    return {
        "delta": float(sign * dq * ndtr(sign * d1)),
        "gamma": float(dq * density / (s * sigma * sqrt(t))),
        "vega": float(s * dq * density * sqrt(t) * 0.01),
        "theta": float((
            -s * dq * density * sigma / (2 * sqrt(t))
            - sign * r * k * df * ndtr(sign * d2)
            + sign * q * s * dq * ndtr(sign * d1)
        ) / 365),
        "rho": float(sign * k * t * df * ndtr(sign * d2) * 0.01),
        "dividend_rho": float(-sign * s * t * dq * ndtr(sign * d1) * 0.01),
    }


def finite_difference_greeks(
    frame: pd.DataFrame,
    price: PriceFunction,
    option_type: OptionType,
    steps: dict,
    multiplier: float = 1.0,
) -> pd.DataFrame:
    """Central differences with second-order one-sided first derivatives at boundaries."""
    if multiplier <= 0 or any(value <= 0 for value in steps.values()):
        raise ValueError("Finite difference steps must be strictly positive.")
    base = price(frame, option_type)

    def derivative(
        field: str,
        values: NDArray,
        step: float | NDArray,
        *,
        lower: float = -np.inf,
        upper: float = np.inf,
        squared_input: bool = False,
    ) -> tuple[NDArray, NDArray, NDArray]:
        h = np.broadcast_to(np.asarray(step) * multiplier, values.shape)
        near_lower = values - h < lower
        near_upper = values + h > upper
        left = np.where(near_lower, values + h, values - h)
        right = np.where(near_lower, values + 2 * h, values + h)
        right = np.where(near_upper, values - 2 * h, right)
        if ((left < lower) | (left > upper) | (right < lower) | (right > upper)).any():
            raise ValueError(f"Finite difference step exceeds valid range for {field}.")
        if squared_input:
            left, right = left**2, right**2
        f_left = price(frame.assign(**{field: left}), option_type)
        f_right = price(frame.assign(**{field: right}), option_type)
        central = (f_right - f_left) / (2 * h)
        forward = (-3 * base + 4 * f_left - f_right) / (2 * h)
        backward = (3 * base - 4 * f_left + f_right) / (2 * h)
        estimate = np.where(near_lower, forward, np.where(near_upper, backward, central))
        return estimate, f_left, f_right

    spot = frame["spot"].to_numpy(dtype=float)
    spot_step = spot * steps["spot_fraction"]
    if multiplier * steps["spot_fraction"] >= 1:
        raise ValueError("Spot step must be smaller than spot.")
    delta, spot_down, spot_up = derivative("spot", spot, spot_step, lower=0)
    gamma = (spot_up - 2 * base + spot_down) / (multiplier * spot_step)**2

    rates = {}
    for field in ("rate", "dividend"):
        values = frame[field].to_numpy(dtype=float)
        rates[field] = derivative(field, values, steps["rate_step"])[0] * 0.01
    volatilities = {}
    for field in ("initial_variance", "long_run_variance"):
        volatility = np.sqrt(frame[field].to_numpy(dtype=float))
        volatilities[field] = derivative(
            field, volatility, steps["volatility_step"], lower=0, squared_input=True
        )[0] * 0.01

    maturity = frame["maturity"].to_numpy(dtype=float)
    theta = -derivative("maturity", maturity, steps["maturity_step"], lower=0)[0] / 365
    extra = {}
    for field in ("mean_reversion", "vol_of_variance"):
        values = frame[field].to_numpy(dtype=float)
        lower = np.finfo(float).eps if field == "mean_reversion" else 0
        extra[field] = derivative(field, values, steps["parameter_step"], lower=lower)[0]
    correlation = derivative(
        "correlation", frame["correlation"].to_numpy(dtype=float),
        steps["correlation_step"], lower=-1, upper=1,
    )[0]
    return pd.DataFrame({
        "delta": delta, "gamma": gamma, "vega": volatilities["initial_variance"],
        "theta": theta, "rho": rates["rate"], "dividend_rho": rates["dividend"],
        "long_run_vega": volatilities["long_run_variance"],
        **extra, "correlation": correlation,
    }, index=frame.index)


def double_precision_model(model: PricingModel) -> PricingModel:
    """Copy smooth models with their fitted weights and float64 arithmetic."""
    if isinstance(model, NeuralPricer):
        return copy.deepcopy(model).double()
    if isinstance(model, NeuralEnsemble):
        return NeuralEnsemble([copy.deepcopy(member).double() for member in model.members])
    return model


def automatic_greeks(
    model: NeuralPricer | NeuralEnsemble, frame: pd.DataFrame, option_type: OptionType
) -> pd.DataFrame:
    """Differentiate the physical price, including the changing strike-to-spot ratio."""
    if isinstance(model, NeuralEnsemble):
        tables = [automatic_greeks(member, frame, option_type) for member in model.members]
        return sum(tables[1:], tables[0].copy()) / len(tables)
    physical = torch.tensor(
        frame.loc[:, PHYSICAL_FIELDS].to_numpy(), dtype=model.feature_mean.dtype,
        requires_grad=True,
    )
    prices = model.tensor_price(physical, option_type)
    first = torch.autograd.grad(prices.sum(), physical, create_graph=True)[0]
    second = torch.autograd.grad(first[:, 0].sum(), physical)[0][:, 0]
    g = first.detach().numpy()
    return pd.DataFrame({
        "delta": g[:, 0], "gamma": second.detach().numpy(),
        "vega": g[:, 5] * 2 * np.sqrt(frame["initial_variance"].to_numpy()) * 0.01,
        "theta": -g[:, 2] / 365,
        "rho": g[:, 3] * 0.01, "dividend_rho": g[:, 4] * 0.01,
        "long_run_vega": g[:, 6] * 2 * np.sqrt(frame["long_run_variance"].to_numpy()) * 0.01,
        "mean_reversion": g[:, 7], "vol_of_variance": g[:, 8], "correlation": g[:, 9],
    }, index=frame.index)


def validation_units(greeks: pd.DataFrame, spot: pd.Series) -> pd.DataFrame:
    """Keep delta dimensionless, scale gamma by spot and divide other Greeks by spot."""
    result = greeks.div(spot.to_numpy(), axis=0)
    result["delta"] = greeks["delta"]
    result["gamma"] = greeks["gamma"] * spot.to_numpy()
    return result
