from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from derivatives_validation.contracts import EuropeanOption
from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.hedging import delta_hedging_experiment
from derivatives_validation.market import MarketState
from derivatives_validation.models import NeuralPricer, price_options
from derivatives_validation.pricing import black_scholes
from derivatives_validation.sensitivities import (
    automatic_greeks,
    black_scholes_greeks,
    finite_difference_greeks,
)
from derivatives_validation.sensitivity_validation import evaluate_sensitivities, sensitivity_sample

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def bsm_prices(frame, side):
    return np.array([
        black_scholes(
            EuropeanOption(row.strike, row.maturity, side),
            MarketState(row.spot, row.rate, row.dividend, row.initial_variance,
                        row.long_run_variance, row.mean_reversion, row.vol_of_variance,
                        row.correlation),
        )
        for row in frame.itertuples(index=False)
    ])


@pytest.mark.parametrize("side", ["call", "put"])
def test_finite_difference_matches_analytical_black_scholes(side):
    market = MarketState(100, 0.04, 0.02, 0.04, 0.04, 2, 0.3, -0.5)
    option = EuropeanOption(105, 1.2, side)
    frame = pd.DataFrame([{
        **market.__dict__, "strike": option.strike, "maturity": option.maturity,
    }])
    steps = load_yaml(CONFIG / "sensitivity_specifications.yaml")["finite_differences"]
    numerical = finite_difference_greeks(frame, bsm_prices, side, steps).iloc[0]
    analytical = black_scholes_greeks(option, market)
    for greek, expected in analytical.items():
        assert numerical[greek] == pytest.approx(expected, rel=2e-4, abs=1e-5)


def test_automatic_derivatives_match_float64_differences():
    torch.manual_seed(18)
    model = NeuralPricer(8, 2).double()
    frame = generate_partition(load_yaml(CONFIG / "market_parameters.yaml"), "holdout", 2, 3, 41)
    steps = load_yaml(CONFIG / "sensitivity_specifications.yaml")["finite_differences"]
    for side in ("call", "put"):
        automatic = automatic_greeks(model, frame, side)
        numerical = finite_difference_greeks(
            frame, lambda inputs, kind: price_options(model, inputs, kind), side, steps
        )
        np.testing.assert_allclose(automatic, numerical, atol=1e-4, rtol=2e-3)


def test_sensitivity_workflow_and_hedge_identity():
    torch.set_num_threads(1)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    holdout = generate_partition(bounds, "holdout", 3, 3, 42)
    config = load_yaml(CONFIG / "sensitivity_specifications.yaml")
    sample = sensitivity_sample(holdout, config)
    assert len(sample) == 6
    assert sample.groupby("market_id").size().eq(2).all()
    model = NeuralPricer(8, 2)
    tables = evaluate_sensitivities(
        {"neural": model}, sample, config, load_yaml(CONFIG / "validation_criteria.yaml")
    )
    assert len(tables["sensitivity_accuracy"]) == 20
    assert set(tables["sensitivity_acceptance"]["greek"]) == {"delta", "gamma", "vega"}
    details, report = delta_hedging_experiment(sample, tables["greek_predictions"], [-0.1, 0.1])
    expected = (details["reference_delta"] - details["model_delta"]) * details["spot_change"]
    np.testing.assert_allclose(details["incremental_pnl"], expected, atol=1e-10)
    assert len(report) == 2
