from pathlib import Path

import numpy as np
import pandas as pd
import torch

from derivatives_validation.confirmation import confirmation_decisions, remediation_status
from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.models import INPUT_FIELDS, NeuralPricer, pricing_inputs
from derivatives_validation.remediation import financial_components, fit_remediation

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_financial_penalties_for_admissible_and_inadmissible_surfaces():
    inputs = torch.zeros((3, len(INPUT_FIELDS)), dtype=torch.float64)
    inputs[:, 0] = torch.tensor([0.8, 1.0, 1.2])
    inputs[:, 1] = 1
    inputs[:, 4] = 0.04
    inputs.requires_grad_(True)

    def admissible(x):
        m = x[:, 0] - 1
        return 0.3 - 0.2 * m + 0.05 * m.square()

    _, penalty, greek = financial_components(admissible, inputs, training=True)
    assert all(value.item() < 1e-12 for value in penalty.values())
    assert (greek["gamma"] > 0).all()

    def inadmissible(x):
        m = x[:, 0] - 1
        return -0.3 + 0.2 * m - 0.05 * m.square()

    _, penalty, _ = financial_components(inadmissible, inputs, training=True)
    assert all(value.item() > 0 for value in penalty.values())


def test_matched_remediation_preserves_original_and_fits_both_models():
    torch.set_num_threads(1)
    torch.manual_seed(51)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    train = generate_partition(bounds, "train", 6, 3, 51)
    development = generate_partition(bounds, "development", 4, 3, 52)
    model = NeuralPricer(8, 2, residual=True)
    model.set_scaling(pricing_inputs(train))
    original = model.predict(pricing_inputs(development)).copy()
    model_spec = load_yaml(CONFIG / "model_specifications.yaml")
    model_spec["constrained"].update({"max_epochs": 2, "derivative_sample_size": 6})
    model_spec["neural"]["batch_size"] = 8
    remediation_spec = load_yaml(CONFIG / "remediation_specifications.yaml")
    remediation_spec["development_derivative_sample_size"] = 4
    fitted = fit_remediation(
        model, train, development, model_spec, remediation_spec,
        load_yaml(CONFIG / "sensitivity_specifications.yaml"),
    )
    assert set(fitted.models) == {"residual", "unconstrained_refit", "constrained"}
    assert len(fitted.training_history) == 4
    np.testing.assert_allclose(model.predict(pricing_inputs(development)), original)
    for name in ("constrained", "unconstrained_refit"):
        assert np.isfinite(fitted.models[name].predict(pricing_inputs(development))).all()


def test_confirmation_decisions_retain_failures_and_update_register():
    rows = pd.DataFrame({"model": ["residual", "constrained"], "passed": [False, True]})
    tables = {
        "valuation_acceptance": pd.concat([
            rows.assign(criterion="mae_spot"),
            rows.assign(criterion="lower_bound_material_frequency"),
        ]),
        "sensitivity_acceptance": rows,
        "stress_accuracy": rows.rename(columns={"passed": "passed_stress_p95"}).assign(
            regime="all"
        ),
        "confirmation_interval_coverage": rows,
        "portfolio_materiality": rows.rename(columns={"passed": "passed_valuation_materiality"}),
    }
    decisions = confirmation_decisions(tables)
    assert decisions.query("model == 'residual'")["failed_count"].sum() == 6
    assert decisions.query("model == 'constrained'")["category_passed"].all()
    register = pd.DataFrame({
        "model": ["residual", "ridge"], "category": ["valuation", "valuation"],
        "remediation_status": ["open", "open"],
    })
    updated = remediation_status(register, decisions)
    assert updated["remediation_status"].tolist() == ["criterion met on confirmation", "open"]
