from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch import nn

from .data import validate_partitions
from .models import (
    NeuralEnsemble,
    NeuralPricer,
    PricingModel,
    boosted_pricer,
    pricing_inputs,
    ridge_pricer,
)


@dataclass
class FittedCandidates:
    models: dict[str, PricingModel]
    histories: pd.DataFrame
    development: pd.DataFrame
    specifications: dict


def fit_neural(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    dev_x: NDArray[np.float64],
    dev_y: NDArray[np.float64],
    settings: dict,
    seed: int,
    *,
    residual: bool = False,
    architecture: dict | None = None,
) -> tuple[NeuralPricer, list[dict]]:
    """Fit with deterministic batches and stop on development valuation MSE."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    architecture = architecture or settings
    depth = architecture["residual_blocks"] if residual else architecture["hidden_layers"]
    model = NeuralPricer(architecture["hidden_width"], depth, residual=residual)
    model.set_scaling(train_x)
    x = torch.as_tensor(train_x, dtype=torch.float32)
    y = torch.as_tensor(train_y, dtype=torch.float32)
    x_dev = torch.as_tensor(dev_x, dtype=torch.float32)
    y_dev = torch.as_tensor(dev_y, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    loss_function = nn.MSELoss()
    history = []
    best_loss = float("inf")
    best_state = None
    stale = 0
    for epoch in range(settings["max_epochs"]):
        model.train()
        train_error = 0.0
        order = torch.randperm(len(x), generator=generator)
        for indices in order.split(settings["batch_size"]):
            optimizer.zero_grad()
            residuals = loss_function(model(x[indices]), y[indices])
            residuals.backward()
            optimizer.step()
            train_error += float(residuals.detach()) * len(indices)
        model.eval()
        with torch.no_grad():
            dev_loss = float(loss_function(model(x_dev), y_dev))
        if not np.isfinite(dev_loss):
            raise ArithmeticError("Neural model estimation produced non-finite loss.")
        history.append(
            {"epoch": epoch + 1, "train_mse": train_error / len(x), "development_mse": dev_loss}
        )
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    if best_state is None:
        raise RuntimeError("Neural estimation did not produce a valid state.")
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def fit_candidates(
    train: pd.DataFrame, development: pd.DataFrame, specifications: dict
) -> FittedCandidates:
    """Estimate all frozen baseline specifications using only the fitting partitions."""
    validate_partitions({"train": train, "development": development})
    train_x, dev_x = pricing_inputs(train), pricing_inputs(development)
    train_y = train["normalised_call"].to_numpy()
    dev_y = development["normalised_call"].to_numpy()
    settings = specifications["neural"]
    candidates: dict[str, PricingModel] = {}
    traces = []
    metrics = []

    def evaluate(name: str, model: PricingModel, seconds: float, parameters: int | None) -> None:
        error = model.predict(dev_x) - dev_y
        metrics.append(
            {
                "model": name, "development_mae": float(np.mean(np.abs(error))),
                "development_rmse": float(np.sqrt(np.mean(error**2))),
                "parameter_count": parameters, "fit_seconds": seconds,
            }
        )

    models = {
        "ridge": ridge_pricer(**specifications["ridge"]),
        "gradient_boosted": boosted_pricer(settings["seeds"][0], **specifications["boosted"]),
    }
    for name, model in models.items():
        start = perf_counter()
        model.fit(train_x, train_y)
        elapsed = perf_counter() - start
        parameter_count = int(model[-1].coef_.size + 1) if name == "ridge" else None
        candidates[name] = model
        evaluate(name, model, elapsed, parameter_count)

    members = []
    ensemble_seconds = 0.0
    for seed in settings["seeds"]:
        start = perf_counter()
        member, history = fit_neural(train_x, train_y, dev_x, dev_y, settings, seed)
        elapsed = perf_counter() - start
        ensemble_seconds += elapsed
        members.append(member)
        traces.extend({"model": "feedforward", "seed": seed, **row} for row in history)
        count = sum(parameter.numel() for parameter in member.parameters())
        evaluate(f"feedforward_seed_{seed}", member, elapsed, count)
    candidates["feedforward"] = members[0]
    ensemble = NeuralEnsemble(members)
    candidates["ensemble"] = ensemble
    evaluate(
        "ensemble", ensemble, ensemble_seconds,
        sum(parameter.numel() for member in members for parameter in member.parameters()),
    )

    start = perf_counter()
    residual, history = fit_neural(
        train_x, train_y, dev_x, dev_y, settings, settings["seeds"][0],
        residual=True, architecture=specifications["residual"],
    )
    candidates["residual"] = residual
    traces.extend(
        {"model": "residual", "seed": settings["seeds"][0], **row} for row in history
    )
    evaluate(
        "residual", residual, perf_counter() - start,
        sum(parameter.numel() for parameter in residual.parameters()),
    )
    return FittedCandidates(candidates, pd.DataFrame(traces), pd.DataFrame(metrics), specifications)


def save_neural(model: NeuralPricer, path: Path) -> None:
    """Store architecture and fitted tensors for a locally estimated network."""
    torch.save(
        {
            "width": model.width, "depth": model.depth, "residual": model.residual,
            "state_dict": model.state_dict(),
        },
        path,
    )


def load_neural(path: Path) -> NeuralPricer:
    """Restore a saved neural architecture and its tensor state."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = NeuralPricer(state["width"], state["depth"], residual=state["residual"])
    model.load_state_dict(state["state_dict"])
    model.eval()
    return model


def save_candidates(fitted: FittedCandidates, destination: Path, data_hashes: dict) -> None:
    """Save local model artifacts with their estimation specification and provenance."""
    destination.mkdir(parents=True, exist_ok=True)
    filenames = []
    for name in ("ridge", "gradient_boosted"):
        filename = f"{name}.joblib"
        joblib.dump(fitted.models[name], destination / filename)
        filenames.append(filename)
    residual = fitted.models["residual"]
    save_neural(residual, destination / "residual.pt")
    filenames.append("residual.pt")
    ensemble = fitted.models["ensemble"]
    for index, member in enumerate(ensemble.members):
        filename = f"feedforward_{index}.pt"
        save_neural(member, destination / filename)
        filenames.append(filename)
    fitted.histories.to_csv(destination / "training_history.csv", index=False)
    fitted.development.to_csv(destination / "development_metrics.csv", index=False)
    manifest = {
        "specifications": fitted.specifications, "data_hashes": data_hashes,
        "package_versions": {
            package: version(package)
            for package in ("model-risk-validation", "numpy", "scikit-learn", "torch")
        },
        "ensemble_members": len(ensemble.members),
        "artifact_sha256": {
            name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
            for name in filenames
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def load_candidates(destination: Path) -> dict[str, PricingModel]:
    """Restore artifacts created by this project and check their recorded hashes."""
    metadata = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    for filename, checksum in metadata["artifact_sha256"].items():
        if hashlib.sha256((destination / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Model artifact checksum mismatch: {filename}.")
    members = [
        load_neural(destination / f"feedforward_{index}.pt")
        for index in range(metadata["ensemble_members"])
    ]
    return {
        "ridge": joblib.load(destination / "ridge.joblib"),
        "gradient_boosted": joblib.load(destination / "gradient_boosted.joblib"),
        "feedforward": members[0],
        "ensemble": NeuralEnsemble(members),
        "residual": load_neural(destination / "residual.pt"),
    }
