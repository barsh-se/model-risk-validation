from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import EuropeanOption
from .market import MarketState


@dataclass(frozen=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
    lower_95: float
    upper_95: float
    paths: int
    steps: int


def monte_carlo_price(
    option: EuropeanOption,
    market: MarketState,
    *,
    paths: int = 32768,
    steps: int = 128,
    seed: int = 73,
) -> MonteCarloEstimate:
    """Discount payoff using full-truncation Euler and antithetic pairs.

    Standard errors use the independent pair averages. The confidence interval
    measures sampling uncertainty conditional on the discretisation scheme.
    """
    if paths < 4 or paths % 2 or steps < 1:
        raise ValueError("Use an even path count of at least four and positive steps.")
    if option.maturity == 0:
        payoff = float(option.payoff(market.spot))
        return MonteCarloEstimate(payoff, 0.0, payoff, payoff, paths, steps)

    dt = option.maturity / steps
    half = paths // 2
    rng = np.random.default_rng(seed)
    log_spot = np.full(paths, np.log(market.spot))
    variance = np.full(paths, market.initial_variance, dtype=float)
    independent_scale = np.sqrt(1.0 - market.correlation**2)

    for _ in range(steps):
        independent = rng.standard_normal((2, half))
        variance_shock = np.concatenate((independent[0], -independent[0]))
        independent_spot = np.concatenate((independent[1], -independent[1]))
        spot_shock = market.correlation * variance_shock + independent_scale * independent_spot
        positive_variance = np.maximum(variance, 0.0)
        diffusion = np.sqrt(positive_variance * dt)
        log_spot += (market.rate - market.dividend - 0.5 * positive_variance) * dt
        log_spot += diffusion * spot_shock
        variance += market.mean_reversion * (market.long_run_variance - positive_variance) * dt
        variance += market.vol_of_variance * diffusion * variance_shock

    payoff = market.discount(option.maturity) * option.payoff(np.exp(log_spot))
    pair_payoff = (payoff[:half] + payoff[half:]) / 2
    price = float(pair_payoff.mean())
    standard_error = float(pair_payoff.std(ddof=1) / np.sqrt(half))
    return MonteCarloEstimate(
        price, standard_error, price - 1.96 * standard_error,
        price + 1.96 * standard_error, paths, steps,
    )
