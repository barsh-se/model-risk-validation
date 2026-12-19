from dataclasses import replace

import pytest

from derivatives_validation.contracts import EuropeanOption
from derivatives_validation.market import MarketState
from derivatives_validation.monte_carlo import monte_carlo_price
from derivatives_validation.pricing import heston_price

MARKET = MarketState(100, 0.03, 0.01, 0.04, 0.04, 2, 0.3, -0.65)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_monte_carlo_reference_agreement(option_type):
    option = EuropeanOption(100, 1, option_type)
    estimate = monte_carlo_price(option, MARKET, paths=32768, steps=128, seed=73)
    reference = heston_price(option, MARKET)
    assert abs(estimate.price - reference) <= 4 * estimate.standard_error + 0.03
    assert estimate.upper_95 - estimate.price == pytest.approx(1.96 * estimate.standard_error)


def test_seed_repeatability_and_expiration():
    option = EuropeanOption(105, 0.25)
    kwargs = {"paths": 1024, "steps": 16, "seed": 19}
    assert monte_carlo_price(option, MARKET, **kwargs) == monte_carlo_price(
        option, MARKET, **kwargs
    )
    expired = monte_carlo_price(replace(option, maturity=0), MARKET, **kwargs)
    assert expired.price == expired.standard_error == 0


def test_zero_variance_limit():
    market = replace(MARKET, initial_variance=0, long_run_variance=0)
    option = EuropeanOption(98, 1)
    result = monte_carlo_price(option, market, paths=1024, steps=32)
    assert result.price == pytest.approx(heston_price(option, market), abs=1e-10)
    assert result.standard_error < 1e-10


def test_odd_path_count_rejected():
    with pytest.raises(ValueError):
        monte_carlo_price(EuropeanOption(100, 1), MARKET, paths=101)
