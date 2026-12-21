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


def quantlib_comparison(specification: dict) -> pd.DataFrame:
    """Compare Heston prices with a separate analytic engine at identical day counts."""
    try:
        import QuantLib as ql
    except ImportError as error:
        raise ImportError("Install the reference extra to run the QuantLib comparison.") from error

    today = ql.Date(15, ql.January, 2020)
    day_count = ql.Actual365Fixed()
    settings = ql.Settings.instance()
    previous_date = settings.evaluationDate
    rows = []
    try:
        settings.evaluationDate = today
        for entry in specification["cases"]:
            values = dict(entry)
            name = values.pop("name")
            strike = values.pop("strike")
            requested_maturity = values.pop("maturity")
            market = MarketState(**values)
            days = max(1, round(365 * requested_maturity))
            expiry = today + days
            maturity = day_count.yearFraction(today, expiry)
            rate = ql.YieldTermStructureHandle(
                ql.FlatForward(today, market.rate, day_count, ql.Continuous)
            )
            dividend = ql.YieldTermStructureHandle(
                ql.FlatForward(today, market.dividend, day_count, ql.Continuous)
            )
            spot = ql.QuoteHandle(ql.SimpleQuote(market.spot))
            process = ql.HestonProcess(
                rate, dividend, spot, market.initial_variance, market.mean_reversion,
                market.long_run_variance, market.vol_of_variance, market.correlation,
            )
            engine = ql.AnalyticHestonEngine(ql.HestonModel(process), 192)
            for side, kind in (("call", ql.Option.Call), ("put", ql.Option.Put)):
                contract = ql.VanillaOption(
                    ql.PlainVanillaPayoff(kind, strike), ql.EuropeanExercise(expiry)
                )
                contract.setPricingEngine(engine)
                independent = contract.NPV()
                own = heston_price(EuropeanOption(strike, maturity, side), market, adaptive=True)
                error_spot = abs(independent - own) / market.spot
                rows.append({
                    "case": name, "option_type": side, "maturity_days": days,
                    "matched_maturity_years": maturity, "quantlib_price": independent,
                    "heston_adaptive_price": own, "absolute_error_spot": error_spot,
                    "within_tolerance": error_spot
                    <= specification["quadrature"]["tolerance_spot_normalised"],
                    "quantlib_version": ql.__version__,
                })
    finally:
        settings.evaluationDate = previous_date
    return pd.DataFrame(rows)
