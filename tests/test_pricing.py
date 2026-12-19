from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import qmc

from derivatives_validation.contracts import EuropeanOption
from derivatives_validation.market import MarketState
from derivatives_validation.pricing import (
    black_scholes,
    heston_characteristic,
    heston_price,
    price_bounds,
)

MARKET = MarketState(100.0, 0.05, 0.0, 0.04, 0.04, 2.0, 0.30, -0.70)


def test_contract_and_market_validation():
    with pytest.raises(ValueError):
        EuropeanOption(-1.0, 1.0)
    with pytest.raises(ValueError):
        EuropeanOption(100.0, -1.0)
    with pytest.raises(ValueError):
        replace(MARKET, correlation=1.1)
    with pytest.raises(ValueError):
        replace(MARKET, initial_variance=-0.01)


def test_black_scholes_known_value_and_put_call_parity():
    call = EuropeanOption(100.0, 1.0)
    put = replace(call, option_type="put")
    assert black_scholes(call, MARKET) == pytest.approx(10.4505835722, abs=1e-9)
    assert black_scholes(put, MARKET) == pytest.approx(5.5735260223, abs=1e-9)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_expiry_and_zero_volatility(option_type):
    option = EuropeanOption(95.0, 0.0, option_type)
    assert heston_price(option, MARKET) == float(option.payoff(MARKET.spot))
    zero = replace(MARKET, initial_variance=0, long_run_variance=0)
    future = replace(option, maturity=1.0)
    assert heston_price(future, zero) == pytest.approx(price_bounds(future, zero)[0])


def test_deterministic_variance_limit():
    market = replace(MARKET, initial_variance=0.09, vol_of_variance=0)
    contract = EuropeanOption(95.0, 1.5)
    sigma = np.sqrt(market.integrated_expected_variance(1.5) / 1.5)
    assert heston_price(contract, market) == pytest.approx(
        black_scholes(contract, market, sigma), abs=1e-10
    )
    small_xi = replace(market, vol_of_variance=1e-5)
    assert heston_price(contract, small_xi) == pytest.approx(
        heston_price(contract, market), abs=1e-4
    )


def test_characteristic_function_identities():
    frequencies = np.array([0, -1j, 0.5, -0.5, 2.0, -2.0])
    phi = heston_characteristic(frequencies, 1.0, MARKET)
    np.testing.assert_allclose(phi[:2], 1.0)
    np.testing.assert_allclose(phi[2::2], phi[3::2].conjugate())
    assert np.all(np.abs(phi[2:]) <= 1)


@pytest.mark.parametrize(
    "market,contract",
    [
        (MARKET, EuropeanOption(100.0, 1.0)),
        (replace(MARKET, dividend=0.03), EuropeanOption(120.0, 2.5)),
        (replace(MARKET, vol_of_variance=0.8, correlation=-0.85), EuropeanOption(90.0, 0.1)),
        (replace(MARKET, initial_variance=0.01, long_run_variance=0.01),
         EuropeanOption(100.0, 0.08)),
    ],
)
def test_quadrature_convergence(market, contract):
    standard = heston_price(contract, market)
    refined = heston_price(contract, market, order=1024, cutoff=1000)
    adaptive = heston_price(contract, market, adaptive=True)
    assert standard == pytest.approx(refined, abs=2e-5)
    assert refined == pytest.approx(adaptive, abs=2e-5)


def test_quadrature_over_parameter_space():
    samples = qmc.scale(
        qmc.LatinHypercube(9, seed=2026).random(128),
        [0.65, 0.08, -0.02, 0, 0.01, 0.01, 0.5, 0.10, -0.90],
        [1.45, 3.00, 0.08, 0.05, 0.16, 0.16, 5.0, 0.90, 0.70],
    )
    for moneyness, time, rate, dividend, v0, theta, kappa, xi, rho in samples:
        market = MarketState(100, rate, dividend, v0, theta, kappa, xi, rho)
        contract = EuropeanOption(100 * moneyness, time)
        assert heston_price(contract, market) == pytest.approx(
            heston_price(contract, market, order=1024, cutoff=1000), abs=2e-5
        )


@given(
    strike=st.floats(min_value=70, max_value=135),
    maturity=st.floats(min_value=0.2, max_value=3),
    scale=st.floats(min_value=0.5, max_value=3),
)
def test_reference_financial_properties(strike, maturity, scale):
    call = EuropeanOption(strike, maturity)
    put = replace(call, option_type="put")
    value = heston_price(call, MARKET)
    put_value = heston_price(put, MARKET)
    lower, upper = price_bounds(call, MARKET)
    assert lower - 1e-7 <= value <= upper + 1e-7
    expected_parity = MARKET.discount(maturity) * (MARKET.forward(maturity) - strike)
    assert value - put_value == pytest.approx(expected_parity, abs=1e-9)
    scaled = heston_price(
        replace(call, strike=strike * scale), replace(MARKET, spot=MARKET.spot * scale)
    )
    assert scaled == pytest.approx(value * scale, abs=1e-8)


def test_reference_strike_monotonicity_and_convexity():
    strikes = np.arange(70.0, 141.0, 5.0)
    values = np.array([heston_price(EuropeanOption(k, 1.0), MARKET) for k in strikes])
    assert np.all(np.diff(values) <= 0)
    assert np.all(np.diff(values, n=2) >= 0)
