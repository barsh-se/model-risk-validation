from pathlib import Path

import numpy as np
import pytest

from derivatives_validation.contracts import EuropeanOption
from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.market import MarketState
from derivatives_validation.pricing import heston_price
from derivatives_validation.validation import (
    clustered_error_intervals,
    consistency_summary,
    error_statistics,
    evaluate_valuation,
    financial_violations,
    pricing_errors,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs"


class ReferenceModel:
    def predict(self, inputs):
        return np.array([
            heston_price(EuropeanOption(strike, time), MarketState(1, r, q, v, th, k, xi, rho))
            for strike, time, r, q, v, th, k, xi, rho in inputs
        ])


class BrokenModel:
    def predict(self, inputs):
        return -0.1 - inputs[:, 0] ** 2


def test_reference_passes_consistency_and_broken_model_is_detected():
    frame = generate_partition(load_yaml(CONFIG / "market_parameters.yaml"), "holdout", 4, 3, 20)
    design = load_yaml(CONFIG / "validation_design.yaml")
    perturbations = design["financial_perturbations"]
    reference = financial_violations(ReferenceModel(), frame, "call", perturbations)
    assert reference.to_numpy().max() < 1e-6
    broken = financial_violations(BrokenModel(), frame, "call", perturbations)
    report = consistency_summary(broken, frame["spot"], 1e-7, 1e-4).set_index("check")
    assert report.loc["nonnegative", "material_frequency"] == 1
    assert report.loc["strike_convexity", "material_frequency"] > 0


def test_cluster_bootstrap_and_evaluation():
    frame = generate_partition(load_yaml(CONFIG / "market_parameters.yaml"), "holdout", 4, 3, 21)
    errors = pricing_errors(ReferenceModel(), frame, "call")
    assert error_statistics(errors)["mae_spot"] < 1e-8
    intervals = clustered_error_intervals(errors, 100, 12, 0.95)
    assert intervals["mae_spot_ci_low"] <= intervals["mae_spot_ci_high"]
    assert intervals == clustered_error_intervals(errors, 100, 12, 0.95)
    design = load_yaml(CONFIG / "validation_design.yaml")
    design["bootstrap"]["replicates"] = 100
    tables = evaluate_valuation(
        {"reference": ReferenceModel(), "broken": BrokenModel()},
        frame, design, load_yaml(CONFIG / "validation_criteria.yaml"),
    )
    acceptance = tables["valuation_acceptance"]
    assert acceptance.loc[acceptance.model == "reference", "passed"].all()
    assert not acceptance.loc[acceptance.model == "broken", "passed"].all()
    assert len(tables["valuation_predictions"]) == 4 * len(frame)


def test_bootstrap_requires_multiple_clusters():
    frame = generate_partition(load_yaml(CONFIG / "market_parameters.yaml"), "holdout", 1, 3, 33)
    with pytest.raises(ValueError, match="multiple independent"):
        clustered_error_intervals(pricing_errors(ReferenceModel(), frame, "call"), 10, 1, 0.95)
