from pathlib import Path

import numpy as np
import torch

from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.explainability import (
    evaluate_explanations,
    exact_shap,
    integrated_gradients,
)
from derivatives_validation.models import INPUT_FIELDS, NeuralEnsemble, NeuralPricer, pricing_inputs
from derivatives_validation.stress import apply_scenario, evaluate_stress, parameter_regime

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_exact_shap_linear_model_and_efficiency():
    coefficients = np.array([2.0, -3.0, 0.5])
    points = np.array([[1., 2., 3.], [3., 0., -1.]])
    background = np.array([[0., 0., 0.], [1., 1., 1.]])
    values, completeness = exact_shap(lambda x: x @ coefficients + 0.5, points, background)
    np.testing.assert_allclose(values, (points - background.mean(0)) * coefficients, atol=1e-12)
    np.testing.assert_allclose(completeness, 0, atol=1e-12)


def test_integrated_gradients_completeness():
    torch.manual_seed(3)
    model = NeuralPricer(8, 2).double()
    points = np.random.default_rng(2).normal(size=(4, len(INPUT_FIELDS)))
    baseline = np.zeros(len(INPUT_FIELDS))
    attribution, completion = integrated_gradients(model, points, baseline, 48)
    assert attribution.shape == points.shape
    np.testing.assert_allclose(completion, 0, atol=1e-8)


def test_scenario_physical_inputs_and_regimes():
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    base = generate_partition(bounds, "stress", 3, 3, 73)
    shocked = apply_scenario(base, {"name": "shock", "multiply": {"spot": 0.7}})
    np.testing.assert_allclose(shocked["strike"], base["strike"])
    np.testing.assert_allclose(shocked["strike_over_spot"], base["strike"] / shocked["spot"])
    deep = apply_scenario(base, {"name": "deep", "set": {"strike_over_spot": 1.8}})
    assert set(parameter_regime(deep, bounds, 0.05)) == {"extrapolation"}
    boundary = apply_scenario(base, {"name": "near", "set": {"maturity": 0.08}})
    assert set(parameter_regime(boundary, bounds, 0.05)) <= {"boundary", "extrapolation"}


def test_stress_outputs_with_small_fixture():
    torch.set_num_threads(1)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    base = generate_partition(bounds, "stress", 3, 3, 74)
    stress = load_yaml(CONFIG / "stress_scenarios.yaml")
    stress["scenarios"] = [stress["scenarios"][0], stress["scenarios"][1]]
    inputs = pricing_inputs(base)
    members = [NeuralPricer(8, 2), NeuralPricer(8, 2)]
    for member in members:
        member.set_scaling(inputs)
    tables = evaluate_stress(
        {"ensemble": NeuralEnsemble(members)}, base, bounds, stress,
        load_yaml(CONFIG / "validation_design.yaml"),
        load_yaml(CONFIG / "validation_criteria.yaml"),
    )
    assert len(tables["stress_reference_checks"]) == 2
    assert len(tables["stress_predictions"]) == 4 * len(base)
    assert len(tables["stress_seed_stability"]) == 4
    assert len(tables["input_noise"]) == 2


def test_explanation_workflow_returns_reference_contributions():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    train = generate_partition(bounds, "train", 3, 2, 120)
    holdout = generate_partition(bounds, "holdout", 3, 2, 121)
    model = NeuralPricer(6, 2)
    model.set_scaling(pricing_inputs(train))
    config = load_yaml(CONFIG / "explainability_specifications.yaml")
    config.update({
        "explanation_contracts": 2, "background_contracts": 2,
        "response_background": 2, "partial_dependence_points": 3,
    })
    result = evaluate_explanations({"neural": model}, train, holdout, bounds, config)
    assert len(result["shap_attributions"]) == 2 * len(INPUT_FIELDS)
    assert result["explanation_stability"]["completeness_error"].abs().max() < 1e-10
    assert len(result["economic_response_summary"]) == len(INPUT_FIELDS)
    assert len(result["partial_dependence"]) == 3 * len(INPUT_FIELDS)
