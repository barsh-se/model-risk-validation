from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .data import validate_partitions
from .models import INPUT_FIELDS, NeuralPricer, PricingModel, price_options, pricing_inputs
from .sensitivities import finite_difference_greeks, reference_prices, validation_units

MONEYNESS = INPUT_FIELDS.index("strike_over_spot")
MATURITY = INPUT_FIELDS.index("maturity")
RATE = INPUT_FIELDS.index("rate")
DIVIDEND = INPUT_FIELDS.index("dividend")
VARIANCE = INPUT_FIELDS.index("initial_variance")


@dataclass
class RemediatedModels:
    models: dict[str, NeuralPricer]
    training_history: pd.DataFrame
    estimation_summary: pd.DataFrame


def financial_components(
    model: NeuralPricer, inputs: torch.Tensor, *, training: bool
) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Differentiate the dimensionless call and calculate financial penalties."""
    call = model(inputs)
    first = torch.autograd.grad(call.sum(), inputs, create_graph=True)[0]
    second = torch.autograd.grad(
        first[:, MONEYNESS].sum(), inputs, create_graph=training, retain_graph=training
    )[0][:, MONEYNESS]
    m = inputs[:, MONEYNESS]
    t = inputs[:, MATURITY]
    discount = torch.exp(-inputs[:, RATE] * t)
    prepaid = torch.exp(-inputs[:, DIVIDEND] * t)
    lower = (prepaid - m * discount).clamp(min=0)
    strike_slope = first[:, MONEYNESS]
    delta = call - m * strike_slope
    gamma = m.square() * second
    vega = 0.02 * inputs[:, VARIANCE].sqrt() * first[:, VARIANCE]
    bounds = (F.relu(lower - call).square() + F.relu(call - prepaid).square()).mean()
    monotonicity = (
        F.relu(-delta).square() + F.relu(delta - prepaid).square()
        + F.relu(strike_slope).square() + F.relu(-discount - strike_slope).square()
    ).mean()
    convexity = F.relu(-gamma).square().mean()
    return call, {"bounds": bounds, "monotonicity": monotonicity, "convexity": convexity}, {
        "delta": delta, "gamma": gamma, "vega": vega,
    }


def _derivative_targets(frame: pd.DataFrame, count: int, seed: int, steps: dict) -> tuple:
    """Select at most one contract per market for reference derivative supervision."""
    selected = frame.groupby("market_id", group_keys=False).sample(n=1, random_state=seed)
    selected = selected.sample(n=min(count, len(selected)), random_state=seed)
    reference = validation_units(
        finite_difference_greeks(selected, reference_prices, "call", steps), selected["spot"]
    )
    mask = frame.index.isin(selected.index)
    targets = pd.DataFrame(0.0, index=frame.index, columns=["delta", "gamma", "vega"])
    targets.loc[selected.index] = reference[["delta", "gamma", "vega"]]
    return torch.tensor(mask), torch.tensor(targets.to_numpy(), dtype=torch.float32)


def _objective(
    model: NeuralPricer, inputs: torch.Tensor, target: torch.Tensor, derivative_mask: torch.Tensor,
    derivative_target: torch.Tensor, weights: dict, component_weights: dict, *, training: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    x = inputs.detach().clone().requires_grad_(True)
    prediction, penalties, greeks = financial_components(model, x, training=training)
    price_loss = F.mse_loss(prediction, target)
    sensitivity = price_loss * 0
    if derivative_mask.any():
        for position, name in enumerate(("delta", "gamma", "vega")):
            sensitivity = sensitivity + component_weights[name] * F.mse_loss(
                greeks[name][derivative_mask], derivative_target[derivative_mask, position]
            )
    components = {"valuation": price_loss, **penalties, "sensitivities": sensitivity}
    total = price_loss + sum(weights[key] * components[key] for key in weights)
    metrics = {name: float(value.detach()) for name, value in components.items()}
    return total, {**metrics, "total": float(total.detach())}


def fit_remediation(
    original: NeuralPricer,
    train: pd.DataFrame,
    development: pd.DataFrame,
    model_spec: dict,
    remediation_spec: dict,
    sensitivity_spec: dict,
) -> RemediatedModels:
    """Fit matched continuations using price-only and financially augmented objectives."""
    validate_partitions({"train": train, "development": development})
    train = train.reset_index(drop=True)
    development = development.reset_index(drop=True)
    neural = model_spec["neural"]
    constrained = model_spec["constrained"]
    seed = remediation_spec["seed"]
    x = torch.tensor(pricing_inputs(train), dtype=torch.float32)
    y = torch.tensor(train["normalised_call"].to_numpy(), dtype=torch.float32)
    dx = torch.tensor(pricing_inputs(development), dtype=torch.float32)
    dy = torch.tensor(development["normalised_call"].to_numpy(), dtype=torch.float32)
    steps = sensitivity_spec["finite_differences"]
    mask, targets = _derivative_targets(
        train, constrained["derivative_sample_size"], seed, steps
    )
    dev_mask, dev_targets = _derivative_targets(
        development, remediation_spec["development_derivative_sample_size"], seed + 1, steps
    )
    penalty_weights = {
        "bounds": constrained["bounds_weight"],
        "monotonicity": constrained["monotonicity_weight"],
        "convexity": constrained["convexity_weight"],
        "sensitivities": constrained["sensitivity_weight"],
    }
    models = {"residual": original}
    history, summaries = [], []
    for name, weights in (
        ("unconstrained_refit", dict.fromkeys(penalty_weights, 0.0)),
        ("constrained", penalty_weights),
    ):
        generator = torch.Generator().manual_seed(seed)
        model = copy.deepcopy(original)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=neural["learning_rate"] * remediation_spec["learning_rate_multiplier"],
            weight_decay=neural["weight_decay"],
        )
        started = perf_counter()
        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        for epoch in range(1, constrained["max_epochs"] + 1):
            model.train()
            metrics = []
            for indices in torch.randperm(len(x), generator=generator).split(neural["batch_size"]):
                optimizer.zero_grad()
                objective, parts = _objective(
                    model, x[indices], y[indices], mask[indices], targets[indices],
                    weights, remediation_spec["sensitivity_component_weights"], training=True,
                )
                objective.backward()
                optimizer.step()
                metrics.append({**parts, "batch_size": len(indices)})
            model.eval()
            _, validation = _objective(
                model, dx, dy, dev_mask, dev_targets, weights,
                remediation_spec["sensitivity_component_weights"], training=False,
            )
            average = {
                f"train_{field}": sum(row[field] * row["batch_size"] for row in metrics) / len(x)
                for field in validation
            }
            history.append({
                "model": name, "epoch": epoch, **average,
                **{f"development_{field}": value for field, value in validation.items()},
            })
            if validation["total"] < best_loss:
                best_loss = validation["total"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
        if best_state is None or not np.isfinite(best_loss):
            raise ArithmeticError("Continuation estimation failed to produce a finite objective.")
        model.load_state_dict(best_state)
        model.eval()
        models[name] = model
        summaries.append({
            "model": name, "selected_epoch": best_epoch,
            "development_objective": best_loss,
            "additional_fit_seconds": perf_counter() - started,
            "supervised_train_contracts": int(mask.sum()),
            "supervised_development_contracts": int(dev_mask.sum()),
        })
    return RemediatedModels(models, pd.DataFrame(history), pd.DataFrame(summaries))


def inference_efficiency(
    models: dict[str, PricingModel], frame: pd.DataFrame, specification: dict
) -> pd.DataFrame:
    """Benchmark warm CPU inference on common contracts and realistic batch sizes."""
    rows = []
    repeats = specification["repeats"]
    for batch in specification["batch_sizes"]:
        if batch > len(frame):
            continue
        sample = frame.sample(n=batch, random_state=specification["seed"])
        pricers = {"heston_reference": partial(reference_prices, order=512, cutoff=500)}
        pricers.update({name: partial(price_options, model) for name, model in models.items()})
        for name, pricer in pricers.items():
            pricer(sample, "call")
            times = []
            for _ in range(repeats):
                start = perf_counter()
                pricer(sample, "call")
                times.append(perf_counter() - start)
            median = float(np.median(times))
            rows.append({
                "model": name, "batch_contracts": batch, "repeats": repeats,
                "median_seconds": median, "p95_seconds": float(np.quantile(times, 0.95)),
                "contracts_per_second": batch / median,
                "median_microseconds_per_contract": median * 1e6 / batch,
            })
    return pd.DataFrame(rows)
