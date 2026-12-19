from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn
from torch.nn import functional as F

from .contracts import OptionType

# Removing the absolute price scale makes homogeneity a structural property.
INPUT_FIELDS = (
    "strike_over_spot", "maturity", "rate", "dividend", "initial_variance",
    "long_run_variance", "mean_reversion", "vol_of_variance", "correlation",
)


def pricing_inputs(frame: pd.DataFrame) -> NDArray[np.float64]:
    """Build dimensionless strike and market features in their canonical order."""
    features = frame.loc[:, INPUT_FIELDS[1:]].copy()
    features.insert(0, "strike_over_spot", frame["strike"] / frame["spot"])
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(frame["spot"]).all():
        raise ValueError("Pricing inputs must be finite with positive spot.")
    if (frame["spot"] <= 0).any():
        raise ValueError("Pricing inputs must be finite with positive spot.")
    if (values[:, 0] <= 0).any() or (values[:, 1] < 0).any():
        raise ValueError("Relative strike must be positive and maturity non-negative.")
    return values


class PricingModel(Protocol):
    """Common interface for approximations of the spot-normalised call price."""

    def predict(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]: ...


def price_options(
    model: PricingModel, frame: pd.DataFrame, option_type: OptionType = "call"
) -> NDArray[np.float64]:
    """Convert normalised prices into currency values, using parity for puts."""
    inputs = pricing_inputs(frame)
    spot = frame["spot"].to_numpy()
    strike = frame["strike"].to_numpy()
    maturity = frame["maturity"].to_numpy()
    normalised = np.asarray(model.predict(inputs), dtype=float).reshape(-1)
    if normalised.shape != spot.shape:
        raise ValueError("Model must return one prediction per contract.")
    call = spot * normalised
    call = np.where(maturity == 0, np.maximum(spot - strike, 0), call)
    if option_type == "call":
        return call
    if option_type == "put":
        return call - spot * np.exp(-frame["dividend"].to_numpy() * maturity) + (
            strike * np.exp(-frame["rate"].to_numpy() * maturity)
        )
    raise ValueError("Option type must be call or put.")


def ridge_pricer(degree: int, alpha: float) -> Pipeline:
    """Regularised polynomial regression on scaled financial inputs."""
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=degree, include_bias=False),
        StandardScaler(), Ridge(alpha=alpha),
    )


def boosted_pricer(random_state: int, **parameters) -> HistGradientBoostingRegressor:
    """Histogram gradient boosted trees with a pre-specified iteration count."""
    return HistGradientBoostingRegressor(
        random_state=random_state, early_stopping=False, **parameters
    )


class ResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.layers(x))


class NeuralPricer(nn.Module):
    """Smooth feedforward or residual network, with training-only feature scaling."""

    def __init__(
        self,
        width: int,
        depth: int,
        *,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.width = width
        self.depth = depth
        self.residual = residual
        n_features = len(INPUT_FIELDS)
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_scale", torch.ones(n_features))
        layers: list[nn.Module] = [nn.Linear(n_features, width), nn.SiLU()]
        if residual:
            layers.extend(ResidualBlock(width) for _ in range(depth))
        else:
            for _ in range(depth - 1):
                layers.extend([nn.Linear(width, width), nn.SiLU()])
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def set_scaling(self, train_inputs: NDArray[np.float64]) -> None:
        scale = train_inputs.std(axis=0)
        dtype = self.feature_mean.dtype
        self.feature_mean.copy_(torch.as_tensor(train_inputs.mean(axis=0), dtype=dtype))
        self.feature_scale.copy_(torch.as_tensor(np.where(scale > 0, scale, 1), dtype=dtype))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        standardised = (inputs - self.feature_mean) / self.feature_scale
        return self.network(standardised).squeeze(-1)

    def predict(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]:
        self.eval()
        with torch.no_grad():
            tensor = torch.as_tensor(inputs, dtype=self.feature_mean.dtype)
            return self(tensor).cpu().numpy().astype(float)

    def tensor_price(
        self, physical: torch.Tensor, option_type: OptionType = "call"
    ) -> torch.Tensor:
        """Differentiable currency price from spot, strike and physical market inputs.

        Columns are spot, strike, maturity, rate, dividend, initial variance,
        long-run variance, mean reversion, vol of variance and correlation.
        """
        spot, strike, maturity = physical[:, 0], physical[:, 1], physical[:, 2]
        inputs = torch.cat(((strike / spot).unsqueeze(1), physical[:, 2:]), dim=1)
        call = spot * self(inputs)
        call = torch.where(maturity == 0, (spot - strike).clamp(min=0), call)
        if option_type == "put":
            return call - spot * torch.exp(-physical[:, 4] * maturity) + (
                strike * torch.exp(-physical[:, 3] * maturity)
            )
        if option_type != "call":
            raise ValueError("Option type must be call or put.")
        return call


class NeuralEnsemble:
    """Equally weighted seed ensemble for point prediction and disagreement."""

    def __init__(self, members: list[NeuralPricer]) -> None:
        if len(members) < 2:
            raise ValueError("An ensemble needs at least two fitted members.")
        self.members = members

    def member_predictions(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.stack([member.predict(inputs) for member in self.members])

    def predict(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.member_predictions(inputs).mean(axis=0)

    def disagreement(self, inputs: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.member_predictions(inputs).std(axis=0, ddof=1)
