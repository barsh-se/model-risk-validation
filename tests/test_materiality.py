from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.materiality import evaluate_materiality, fixed_option_book
from derivatives_validation.models import NeuralEnsemble, NeuralPricer
from derivatives_validation.uncertainty import (
    calibrate_group_error,
    coverage_statistics,
    evaluate_uncertainty,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_group_calibration_uses_market_maxima():
    errors = np.array([1., 2., 3., 4., 5., 6.])
    groups = pd.Series(["a", "a", "b", "b", "c", "c"])
    result = calibrate_group_error(errors, np.ones(6), groups, 0.5)
    assert result.multiplier == 4
    stats = coverage_statistics(errors <= 4, groups, np.full(6, 4.), 30, 1)
    assert stats["contract_coverage"] == pytest.approx(4 / 6)
    assert stats["market_group_coverage"] == pytest.approx(2 / 3)
    assert stats["mean_interval_width_spot"] == 8
    with pytest.raises(ValueError, match="Too few"):
        calibrate_group_error(errors, np.ones(6), groups, 0.95)


def test_uncertainty_and_materiality_pipeline():
    torch.set_num_threads(1)
    torch.manual_seed(15)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    calibration = generate_partition(bounds, "calibration", 12, 2, 88)
    holdout = generate_partition(bounds, "holdout", 4, 3, 89)
    members = [NeuralPricer(8, 2), NeuralPricer(8, 2)]
    models = {"feedforward": members[0], "residual": members[1],
              "ensemble": NeuralEnsemble(members)}
    criteria = load_yaml(CONFIG / "validation_criteria.yaml")
    model_spec = load_yaml(CONFIG / "model_specifications.yaml")
    uncertainty = evaluate_uncertainty(
        models, calibration, [("holdout", holdout)], model_spec, criteria,
        {"replicates": 50, "seed": 2},
    )
    assert len(uncertainty["interval_calibration"]) == 3
    assert len(uncertainty["uncertainty_predictions"]) == 4 * len(holdout)
    raw = uncertainty["uncertainty_coverage"].query("method == 'raw_1_96_ensemble_sd'")
    assert not raw["calibrated"].any()
    specification = {
        "market_count": 2, "contracts_per_market": 2, "quantities": [5, -3],
        "option_types": ["call", "put"], "contract_multiplier": 100,
    }
    book = fixed_option_book(holdout, specification, 3)
    pd.testing.assert_frame_equal(book, fixed_option_book(holdout, specification, 3))
    stress = load_yaml(CONFIG / "stress_scenarios.yaml")
    stress["scenarios"] = stress["scenarios"][:2]
    tables = evaluate_materiality(
        {"feedforward": members[0]}, book, stress,
        load_yaml(CONFIG / "sensitivity_specifications.yaml"), criteria,
    )
    summary = tables["portfolio_materiality"]
    positions = tables["position_materiality"]
    assert len(summary) == 2 and len(tables["aggregate_greeks"]) == 10
    for row in summary.itertuples(index=False):
        group = positions.loc[positions["scenario"] == row.scenario]
        assert row.net_valuation_error == pytest.approx(group["valuation_error"].sum())
        assert row.net_scenario_pnl_error == pytest.approx(group["scenario_pnl_error"].sum())
        assert row.gross_absolute_valuation_error >= abs(row.net_valuation_error)
