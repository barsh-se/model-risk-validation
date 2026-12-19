from pathlib import Path

import numpy as np
import torch

from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.estimation import fit_candidates, load_candidates, save_candidates
from derivatives_validation.models import price_options, pricing_inputs

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_model_estimators_and_artifacts(tmp_path):
    torch.set_num_threads(1)
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    train = generate_partition(bounds, "train", 12, 4, 101)
    dev = generate_partition(bounds, "development", 5, 3, 102)
    specs = load_yaml(CONFIG / "model_specifications.yaml")
    specs["neural"].update(
        {"hidden_width": 12, "hidden_layers": 2, "max_epochs": 3, "batch_size": 16,
         "seeds": [1, 2]}
    )
    specs["residual"].update({"hidden_width": 12, "residual_blocks": 1})
    specs["boosted"]["max_iter"] = 5
    fitted = fit_candidates(train, dev, specs)
    assert set(fitted.models) == {
        "ridge", "gradient_boosted", "feedforward", "residual", "ensemble"
    }
    inputs = pricing_inputs(dev)
    for model in fitted.models.values():
        assert np.isfinite(model.predict(inputs)).all()

    ensemble = fitted.models["ensemble"]
    np.testing.assert_allclose(
        ensemble.predict(inputs), ensemble.member_predictions(inputs).mean(0)
    )
    assert (ensemble.disagreement(inputs) >= 0).all()

    save_candidates(fitted, tmp_path, {"train": "test-fixture", "development": "test-fixture"})
    loaded = load_candidates(tmp_path)
    for name, model in fitted.models.items():
        np.testing.assert_allclose(model.predict(inputs), loaded[name].predict(inputs), atol=1e-7)

    scaled = dev.assign(spot=dev.spot * 2, strike=dev.strike * 2)
    call = price_options(loaded["feedforward"], dev)
    fields = ["spot", "strike", "maturity", "rate", "dividend", "initial_variance",
              "long_run_variance", "mean_reversion", "vol_of_variance", "correlation"]
    raw = torch.tensor(dev[fields].to_numpy(), dtype=torch.float32, requires_grad=True)
    differentiable = loaded["feedforward"].tensor_price(raw)
    np.testing.assert_allclose(differentiable.detach().numpy(), call, atol=1e-5)
    gradient = torch.autograd.grad(differentiable.sum(), raw)[0]
    assert torch.isfinite(gradient).all()
    np.testing.assert_allclose(price_options(loaded["feedforward"], scaled), 2 * call)
    put = price_options(loaded["feedforward"], dev, "put")
    parity = dev.spot * np.exp(-dev.dividend * dev.maturity) - (
        dev.strike * np.exp(-dev.rate * dev.maturity)
    )
    np.testing.assert_allclose(call - put, parity, atol=1e-8)
    expired = dev.assign(maturity=0.0)
    np.testing.assert_allclose(
        price_options(loaded["feedforward"], expired), np.maximum(dev.spot - dev.strike, 0)
    )
