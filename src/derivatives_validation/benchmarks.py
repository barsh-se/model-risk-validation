from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from .contracts import EuropeanOption
from .market import MarketState
from .monte_carlo import monte_carlo_price
from .pricing import heston_price


def benchmark_table(specification: dict) -> pd.DataFrame:
    """Compare quadrature settings and Monte Carlo sampling/discretisation error."""
    rows = []
    numerical = specification["quadrature"]
    simulation = specification["monte_carlo"]
    for entry in specification["cases"]:
        values = dict(entry)
        name = values.pop("name")
        strike = values.pop("strike")
        maturity = values.pop("maturity")
        market = MarketState(**values)
        for option_type in ("call", "put"):
            option = EuropeanOption(strike, maturity, option_type)
            fixed = heston_price(option, market, numerical["order"], numerical["cutoff"])
            refined = heston_price(
                option, market, numerical["refined_order"], numerical["refined_cutoff"]
            )
            adaptive = heston_price(option, market, adaptive=True)
            for steps in simulation["time_steps"]:
                estimate = monte_carlo_price(
                    option, market, paths=simulation["paths"], steps=steps, seed=simulation["seed"]
                )
                rows.append(
                    {
                        "case": name, "option_type": option_type,
                        "feller_margin": market.feller_margin,
                        "fixed_price": fixed, "refined_price": refined, "adaptive_price": adaptive,
                        "quadrature_error": fixed - adaptive,
                        "quadrature_within_tolerance": (
                            abs(fixed - adaptive) / market.spot
                            <= numerical["tolerance_spot_normalised"]
                        ),
                        **asdict(estimate),
                        "mc_minus_reference": estimate.price - adaptive,
                        "reference_in_mc_interval": (
                            estimate.lower_95 <= adaptive <= estimate.upper_95
                        ),
                    }
                )
    return pd.DataFrame(rows)
