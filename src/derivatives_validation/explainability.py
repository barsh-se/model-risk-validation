from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import comb

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from scipy.special import roots_legendre

from .models import INPUT_FIELDS, NeuralEnsemble, NeuralPricer, PricingModel, pricing_inputs
from .sensitivities import double_precision_model, reference_prices

Predictor = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def reference_predict(inputs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalised Heston calls on the same feature representation as the estimators."""
    frame = pd.DataFrame(inputs, columns=INPUT_FIELDS)
    frame["spot"] = 1.0
    frame["strike"] = frame["strike_over_spot"]
    return reference_prices(frame, "call")


@lru_cache(maxsize=4)
def _coalition_weights(n_features: int) -> tuple[NDArray, NDArray]:
    identifiers = np.arange(2**n_features)
    powers = 2 ** np.arange(n_features)
    masks = (identifiers[:, None] & powers[None, :]) != 0
    weights = np.zeros((n_features, len(identifiers)))
    for index, power in enumerate(powers):
        for coalition in identifiers[~masks[:, index]]:
            size = int(masks[coalition].sum())
            marginal_weight = 1 / (n_features * comb(n_features - 1, size))
            weights[index, coalition] -= marginal_weight
            weights[index, coalition | power] += marginal_weight
    return masks, weights


def exact_shap(
    predictor: Predictor, points: NDArray, background: NDArray
) -> tuple[NDArray, NDArray]:
    """Exact interventional SHAP with an empirical, fixed background distribution.

    Enumerate every feature coalition, replacing omitted features with the
    corresponding values from each background row.
    """
    if points.ndim != 2 or background.ndim != 2 or points.shape[1] != background.shape[1]:
        raise ValueError("Points and background must share the same feature dimensions.")
    if len(background) == 0 or not 1 <= points.shape[1] <= 12:
        raise ValueError("Exact SHAP requires a nonempty background and 1 to 12 features.")
    masks, weights = _coalition_weights(points.shape[1])
    attributions, completeness = [], []
    for point in points:
        hybrids = np.where(masks[:, None, :], point[None, None, :], background[None, :, :])
        values = predictor(hybrids.reshape(-1, points.shape[1])).reshape(len(masks), -1).mean(1)
        contribution = weights @ values
        attributions.append(contribution)
        completeness.append(contribution.sum() - (values[-1] - values[0]))
    return np.asarray(attributions), np.asarray(completeness)


def integrated_gradients(
    model: NeuralPricer | NeuralEnsemble,
    points: NDArray,
    baseline: NDArray,
    nodes: int,
) -> tuple[NDArray, NDArray]:
    """Integrate the normalised pricing gradient along a straight baseline path."""
    if isinstance(model, NeuralEnsemble):
        results = [
            integrated_gradients(member, points, baseline, nodes) for member in model.members
        ]
        return (
            np.mean([result[0] for result in results], axis=0),
            np.mean([result[1] for result in results], axis=0),
        )
    quadrature, weights = roots_legendre(nodes)
    alpha = (quadrature + 1) / 2
    weights = weights / 2
    displacement = points - baseline
    path = baseline[None, None, :] + alpha[None, :, None] * displacement[:, None, :]
    tensor = torch.tensor(
        path.reshape(-1, points.shape[1]), dtype=model.feature_mean.dtype, requires_grad=True
    )
    values = model(tensor)
    gradients = torch.autograd.grad(values.sum(), tensor)[0].detach().numpy().reshape(path.shape)
    integral = np.einsum("pnf,n->pf", gradients, weights)
    contribution = displacement * integral
    predicted_change = model.predict(points) - model.predict(baseline.reshape(1, -1))[0]
    return contribution, contribution.sum(axis=1) - predicted_change


def _limits(bounds: dict) -> tuple[NDArray, NDArray]:
    values = np.asarray([bounds[name] for name in INPUT_FIELDS])
    return values[:, 0], values[:, 1]


def select_explanation_rows(frame: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    by_market = frame.groupby("market_id", group_keys=False).sample(n=1, random_state=seed)
    if count > len(by_market):
        raise ValueError("Explanation sample exceeds distinct available markets.")
    return by_market.sample(n=count, random_state=seed).reset_index(drop=True)


def response_diagnostics(
    predictors: dict[str, Predictor],
    points: NDArray,
    background: NDArray,
    bounds: dict,
    specification: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare local feature slopes and average response curves with the reference."""
    lower, upper = _limits(bounds)
    local_rows, dependence_rows = [], []
    for feature_index, feature in enumerate(INPUT_FIELDS):
        span = upper[feature_index] - lower[feature_index]
        step = span * specification["perturbation_fraction"]
        down, up = points.copy(), points.copy()
        down[:, feature_index] = np.maximum(down[:, feature_index] - step, lower[feature_index])
        up[:, feature_index] = np.minimum(up[:, feature_index] + step, upper[feature_index])
        width = up[:, feature_index] - down[:, feature_index]
        reference_change = reference_predict(up) - reference_predict(down)
        reference_slope = reference_change / width
        for model_name, predictor in predictors.items():
            change = predictor(up) - predictor(down)
            slope = change / width
            for index in range(len(points)):
                local_rows.append({
                    "model": model_name, "feature": feature, "point": index,
                    "reference_change": reference_change[index], "model_change": change[index],
                    "reference_slope": reference_slope[index], "model_slope": slope[index],
                    "sign_evaluable": abs(reference_change[index])
                    > specification["significance_tolerance"],
                    "same_sign": np.sign(change[index]) == np.sign(reference_change[index]),
                })
        grid = np.linspace(
            lower[feature_index], upper[feature_index], specification["partial_dependence_points"]
        )
        for value in grid:
            changed = background.copy()
            changed[:, feature_index] = value
            reference = reference_predict(changed).mean()
            for model_name, predictor in predictors.items():
                dependence_rows.append({
                    "model": model_name, "feature": feature, "feature_value": value,
                    "reference_mean_price": reference,
                    "model_mean_price": predictor(changed).mean(),
                })
    return pd.DataFrame(local_rows), pd.DataFrame(dependence_rows)


def evaluate_explanations(
    models: dict[str, PricingModel],
    train: pd.DataFrame,
    holdout: pd.DataFrame,
    bounds: dict,
    specification: dict,
) -> dict[str, pd.DataFrame]:
    """Assess attribution fidelity, local economic response and explanation stability."""
    seed = specification["seed"]
    point_rows = select_explanation_rows(holdout, specification["explanation_contracts"], seed)
    background_rows = select_explanation_rows(train, specification["background_contracts"], seed)
    response_rows = select_explanation_rows(train, specification["response_background"], seed + 1)
    points, background = pricing_inputs(point_rows), pricing_inputs(background_rows)
    lower, upper = _limits(bounds)
    rng = np.random.default_rng(seed)
    shift = rng.choice([-1.0, 1.0], size=points.shape) * (upper - lower)
    nearby = np.clip(points + specification["perturbation_fraction"] * shift, lower, upper)
    reference, reference_completion = exact_shap(reference_predict, points, background)
    nearby_reference, _ = exact_shap(reference_predict, nearby, background)
    attribution, stability, integrated, summary, seed_rows = [], [], [], [], []
    for name, model in models.items():
        values, completion = exact_shap(model.predict, points, background)
        changed, _ = exact_shap(model.predict, nearby, background)
        for index, contract in enumerate(point_rows["contract_id"]):
            stability.append({
                "model": name, "contract_id": contract,
                "shap_l1_shift": float(np.abs(changed[index] - values[index]).sum()),
                "reference_l1_shift": float(
                    np.abs(nearby_reference[index] - reference[index]).sum()
                ),
                "model_price_shift": float(abs(model.predict(nearby[index:index + 1])[0]
                                               - model.predict(points[index:index + 1])[0])),
                "completeness_error": float(completion[index]),
                "reference_completeness_error": float(reference_completion[index]),
            })
            for j, feature in enumerate(INPUT_FIELDS):
                attribution.append({
                    "model": name, "contract_id": contract, "feature": feature,
                    "shap": values[index, j], "reference_shap": reference[index, j],
                    "nearby_shap": changed[index, j],
                    "nearby_reference_shap": nearby_reference[index, j],
                })
        for j, feature in enumerate(INPUT_FIELDS):
            summary.append({
                "model": name, "feature": feature,
                "mean_absolute_shap": float(np.abs(values[:, j]).mean()),
                "reference_mean_absolute_shap": float(np.abs(reference[:, j]).mean()),
                "mean_absolute_shap_error": float(np.abs(values[:, j] - reference[:, j]).mean()),
                "mean_absolute_shap_shift": float(np.abs(changed[:, j] - values[:, j]).mean()),
            })
        if isinstance(model, (NeuralPricer, NeuralEnsemble)):
            promoted = double_precision_model(model)
            ig, residual = integrated_gradients(
                promoted, points, background.mean(0), specification["integrated_gradient_nodes"]
            )
            for index, contract in enumerate(point_rows["contract_id"]):
                for j, feature in enumerate(INPUT_FIELDS):
                    integrated.append({
                        "model": name, "contract_id": contract, "feature": feature,
                        "integrated_gradient": ig[index, j],
                        "completeness_error": residual[index],
                    })

    ensemble = models.get("ensemble")
    if isinstance(ensemble, NeuralEnsemble):
        member_shap = np.stack([
            exact_shap(member.predict, points, background)[0] for member in ensemble.members
        ])
        deviation = member_shap.std(axis=0, ddof=1)
        for index, contract in enumerate(point_rows["contract_id"]):
            for j, feature in enumerate(INPUT_FIELDS):
                seed_rows.append({
                    "contract_id": contract, "feature": feature,
                    "attribution_seed_std": deviation[index, j],
                })

    local, dependence = response_diagnostics(
        {name: model.predict for name, model in models.items()},
        points, pricing_inputs(response_rows), bounds, specification,
    )
    response_summary = []
    for (name, feature), group in local.groupby(["model", "feature"]):
        evaluable = group.loc[group["sign_evaluable"]]
        curve = dependence.loc[
            (dependence["model"] == name) & (dependence["feature"] == feature)
        ]
        response_summary.append({
            "model": name, "feature": feature, "evaluable_sign_comparisons": len(evaluable),
            "sign_agreement": float(evaluable["same_sign"].mean()),
            "local_change_mae": float(
                np.abs(group["model_change"] - group["reference_change"]).mean()
            ),
            "partial_dependence_rmse": float(np.sqrt(np.mean(
                (curve["model_mean_price"] - curve["reference_mean_price"])**2
            ))),
        })
    return {
        "shap_attributions": pd.DataFrame(attribution),
        "shap_feature_summary": pd.DataFrame(summary),
        "explanation_stability": pd.DataFrame(stability),
        "integrated_gradients": pd.DataFrame(integrated),
        "attribution_seed_stability": pd.DataFrame(seed_rows),
        "local_response": local,
        "economic_response_summary": pd.DataFrame(response_summary),
        "partial_dependence": dependence,
    }
