from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import exp, isfinite, log, pi, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

from .contracts import EuropeanOption
from .market import MarketState

Pricer = Callable[[EuropeanOption, MarketState], float]


def price_bounds(option: EuropeanOption, market: MarketState) -> tuple[float, float]:
    """Discounted no-arbitrage bounds under continuous dividend yield."""
    prepaid = market.spot * exp(-market.dividend * option.maturity)
    strike_pv = option.strike * market.discount(option.maturity)
    if option.option_type == "call":
        return max(prepaid - strike_pv, 0.0), prepaid
    return max(strike_pv - prepaid, 0.0), strike_pv


def black_scholes(
    option: EuropeanOption, market: MarketState, volatility: float | None = None
) -> float:
    """Black-Scholes-Merton value using initial volatility by default."""
    sigma = sqrt(market.initial_variance) if volatility is None else volatility
    if not isfinite(sigma) or sigma < 0:
        raise ValueError("Volatility must be finite and non-negative.")
    if option.maturity == 0:
        return float(option.payoff(market.spot))
    std = sigma * sqrt(option.maturity)
    if std == 0:
        return price_bounds(option, market)[0]
    forward = market.forward(option.maturity)
    d1 = log(forward / option.strike) / std + 0.5 * std
    d2 = d1 - std
    sign = 1.0 if option.option_type == "call" else -1.0
    return float(
        market.discount(option.maturity) * sign
        * (forward * ndtr(sign * d1) - option.strike * ndtr(sign * d2))
    )


def heston_characteristic(
    frequency: ArrayLike, maturity: float, market: MarketState
) -> NDArray[np.complex128]:
    """Characteristic function of log(S_T / F_0) under the pricing measure."""
    if not isfinite(maturity) or maturity < 0:
        raise ValueError("Maturity must be finite and non-negative.")
    z = np.asarray(frequency, dtype=np.complex128)
    quadratic = z * (z + 1j)
    xi = market.vol_of_variance
    if xi == 0 or maturity == 0:
        return np.exp(-0.5 * market.integrated_expected_variance(maturity) * quadratic)
    result = np.ones(z.shape, dtype=np.complex128)
    # At z=0 and z=-i the transform equals one. Avoid a removable singularity.
    mask = quadratic != 0
    zz = z[mask]
    qq = quadratic[mask]
    b = market.mean_reversion - 1j * market.correlation * xi * zz
    d = np.sqrt(b * b + xi * xi * qq)
    # Rationalisation avoids cancellation in b-d when vol of variance is small.
    difference = -xi * xi * qq / (b + d)
    g = difference / (b + d)
    one_minus_decay = -np.expm1(-d * maturity)
    denominator = 1 - g * np.exp(-d * maturity)
    log_ratio = np.log1p(g * one_minus_decay / (1 - g))
    c = market.mean_reversion * market.long_run_variance / xi**2 * (
        difference * maturity - 2 * log_ratio
    )
    variance_coefficient = difference / xi**2 * one_minus_decay / denominator
    result[mask] = np.exp(c + variance_coefficient * market.initial_variance)
    return result


@lru_cache(maxsize=16)
def _quadrature_rule(order: int, cutoff: float) -> tuple[NDArray, NDArray]:
    nodes, weights = roots_legendre(order)
    return (nodes + 1) * cutoff / 2, weights * cutoff / 2


def _fourier_difference(
    frequency: ArrayLike, option: EuropeanOption, market: MarketState
) -> NDArray:
    u = np.asarray(frequency, dtype=float)
    z = u - 0.5j
    variance = market.integrated_expected_variance(option.maturity)
    reference_cf = np.exp(-0.5 * variance * z * (z + 1j))
    heston_cf = heston_characteristic(z, option.maturity, market)
    phase = np.exp(1j * u * log(market.forward(option.maturity) / option.strike))
    return np.real(phase * (reference_cf - heston_cf)) / (u * u + 0.25)


def heston_price(
    option: EuropeanOption,
    market: MarketState,
    order: int = 512,
    cutoff: float = 500.0,
    *,
    adaptive: bool = False,
) -> float:
    """Heston price by Lewis inversion with a Black-Scholes control variate.

    The fixed rule supports repeated valuation. The adaptive rule independently
    integrates the same transform to infinity for numerical verification.
    """
    if not isinstance(order, int) or order < 8 or not isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Quadrature requires at least eight nodes and a positive cutoff.")
    if option.maturity == 0:
        return float(option.payoff(market.spot))
    variance = market.integrated_expected_variance(option.maturity)
    reference = black_scholes(option, market, sqrt(max(variance, 0.0) / option.maturity))
    if market.vol_of_variance == 0 or variance == 0:
        return reference

    if adaptive:
        integral, _ = quad(
            lambda u: float(_fourier_difference(u, option, market)),
            0.0, np.inf, epsabs=1e-10, epsrel=1e-9, limit=600,
        )
    else:
        nodes, weights = _quadrature_rule(order, cutoff)
        integral = float(weights @ _fourier_difference(nodes, option, market))

    scale = market.discount(option.maturity) * sqrt(
        market.forward(option.maturity) * option.strike
    ) / pi
    # The same correction applies to calls and puts by put-call parity.
    price = reference + scale * integral
    if not isfinite(price):
        raise ArithmeticError("The Heston integration returned a non-finite price.")
    return price
