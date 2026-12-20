from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from .models import NeuralEnsemble, PricingModel, pricing_inputs


@dataclass(frozen=True)
class ErrorCalibration:
    """Empirical multiplier fitted using maximum score within each market."""

    multiplier: float
    nominal_coverage: float
    market_count: int


def calibrate_group_error(
    absolute_error: NDArray,
    scale: NDArray,
    market_ids: pd.Series,
    nominal_coverage: float,
) -> ErrorCalibration:
    """Order-statistic calibration on grouped maximum scaled absolute errors."""
    errors = np.asarray(absolute_error, dtype=float)
    scales = np.asarray(scale, dtype=float)
    if (
        errors.ndim != 1 or errors.shape != scales.shape or len(errors) != len(market_ids)
        or market_ids.isna().any()
        or not np.isfinite(errors).all() or not np.isfinite(scales).all()
        or (errors < 0).any() or (scales <= 0).any() or not 0 < nominal_coverage < 1
    ):
        raise ValueError("Invalid grouped interval calibration inputs.")
    scores = pd.DataFrame({
        "market": market_ids.to_numpy(), "score": errors / scales,
    }).groupby("market")["score"].max().to_numpy()
    rank = int(np.ceil((len(scores) + 1) * nominal_coverage))
    if len(scores) < 2 or rank > len(scores):
        raise ValueError("Too few calibration markets for the requested coverage.")
    multiplier = float(np.sort(scores)[rank - 1])
    return ErrorCalibration(multiplier, nominal_coverage, len(scores))


def coverage_statistics(
    covered: NDArray, market_ids: pd.Series, half_width: NDArray, replicates: int, seed: int
) -> dict[str, float | int]:
    """Estimate contract and simultaneous market coverage with grouped bootstrap intervals."""
    covered = np.asarray(covered, dtype=bool)
    width = np.asarray(half_width, dtype=float)
    if (
        replicates < 2 or not len(covered) or covered.shape != width.shape
        or len(covered) != len(market_ids) or market_ids.isna().any()
        or not np.isfinite(width).all() or (width < 0).any()
    ):
        raise ValueError("Invalid coverage bootstrap inputs.")
    grouped = pd.DataFrame({
        "market": market_ids.to_numpy(), "covered": covered,
    }).groupby("market")["covered"].agg(["sum", "count", "all"])
    draws = np.random.default_rng(seed).integers(0, len(grouped), (replicates, len(grouped)))
    totals = grouped["sum"].to_numpy()[draws].sum(axis=1)
    counts = grouped["count"].to_numpy()[draws].sum(axis=1)
    contract_ci = np.quantile(totals / counts, [0.025, 0.975])
    group_ci = np.quantile(grouped["all"].to_numpy()[draws].mean(axis=1), [0.025, 0.975])
    return {
        "contracts": len(covered), "markets": len(grouped),
        "contract_coverage": float(covered.mean()),
        "market_group_coverage": float(grouped["all"].mean()),
        "contract_coverage_ci_low": float(contract_ci[0]),
        "contract_coverage_ci_high": float(contract_ci[1]),
        "market_group_coverage_ci_low": float(group_ci[0]),
        "market_group_coverage_ci_high": float(group_ci[1]),
        "mean_interval_width_spot": float(2 * width.mean()),
        "p95_interval_width_spot": float(2 * np.quantile(width, 0.95)),
    }


def _ensemble_quantities(
    models: dict[str, PricingModel], frame: pd.DataFrame
) -> pd.DataFrame:
    ensemble = models.get("ensemble")
    if not isinstance(ensemble, NeuralEnsemble):
        raise ValueError("The uncertainty study requires the fitted neural ensemble.")
    inputs = pricing_inputs(frame)
    members = ensemble.member_predictions(inputs)
    predicted = members.mean(axis=0)
    alternatives = np.stack([
        model.predict(inputs) for name, model in models.items() if name != "ensemble"
    ])
    target = frame["normalised_call"].to_numpy()
    return frame[["market_id", "contract_id"]].assign(
        predicted=predicted, reference=target, absolute_error=np.abs(predicted - target),
        ensemble_disagreement=members.std(axis=0, ddof=1),
        model_disagreement=alternatives.std(axis=0, ddof=1),
    )


def _scales(quantities: pd.DataFrame, floor: float) -> dict[str, NDArray]:
    return {
        "constant_width": np.ones(len(quantities)),
        "ensemble_scaled": np.maximum(quantities["ensemble_disagreement"].to_numpy(), floor),
        "model_disagreement_scaled": np.maximum(
            quantities["model_disagreement"].to_numpy(), floor
        ),
    }


def _rank_diagnostics(
    quantities: pd.DataFrame, thresholds: dict[str, float], severe: float, **identity
) -> list[dict]:
    error = quantities["absolute_error"].to_numpy()
    event = error > severe
    rows = []
    for field, threshold in thresholds.items():
        scores = quantities[field].to_numpy()
        flags = scores > threshold
        rows.append({
            **identity, "measure": field,
            "mean_disagreement": float(scores.mean()),
            "mean_realised_abs_error": float(error.mean()),
            "abs_error_spearman": float(spearmanr(scores, error).statistic)
            if np.ptp(scores) > 0 and np.ptp(error) > 0 else np.nan,
            "severe_error_auc": float(roc_auc_score(event, scores))
            if event.any() and (~event).any() else np.nan,
            "severe_error_frequency": float(event.mean()),
            "calibration_flag_threshold": threshold,
            "flag_frequency": float(flags.mean()),
            "severe_error_recall": float(flags[event].mean()) if event.any() else np.nan,
            "flag_precision": float(event[flags].mean()) if flags.any() else np.nan,
        })
    return rows


def evaluate_uncertainty(
    models: dict[str, PricingModel],
    calibration: pd.DataFrame,
    evaluation_frames: list[tuple[str, pd.DataFrame]],
    model_specification: dict,
    criteria: dict,
    bootstrap: dict,
) -> dict[str, pd.DataFrame]:
    """Calibrate grouped error intervals, then measure coverage on frozen evaluations."""
    nominal = model_specification["ensemble"]["nominal_coverage"]
    if nominal != criteria["uncertainty"]["nominal_coverage"]:
        raise ValueError("Ensemble calibration and acceptance coverage targets must agree.")
    floor = model_specification["ensemble"]["disagreement_floor"]
    quantities = _ensemble_quantities(models, calibration)
    calibrated = {
        method: calibrate_group_error(
            quantities["absolute_error"].to_numpy(), scales, quantities["market_id"], nominal
        )
        for method, scales in _scales(quantities, floor).items()
    }
    calibration_rows = [
        {"method": name, "multiplier": value.multiplier, "nominal_coverage": nominal,
         "calibration_markets": value.market_count}
        for name, value in calibrated.items()
    ]
    flag_thresholds = {
        field: float(quantities[field].quantile(nominal))
        for field in ("ensemble_disagreement", "model_disagreement")
    }
    coverage, predictions, ranks = [], [], []
    for scenario, frame in evaluation_frames:
        estimates = _ensemble_quantities(models, frame)
        if "regime" in frame:
            estimates["regime"] = frame["regime"].to_numpy()
        else:
            estimates["regime"] = "holdout"
        scales = _scales(estimates, floor)
        widths = {
            method: scales[method] * item.multiplier for method, item in calibrated.items()
        }
        widths["raw_1_96_ensemble_sd"] = 1.96 * estimates["ensemble_disagreement"].to_numpy()
        errors = estimates["absolute_error"].to_numpy()
        for method, half_width in widths.items():
            covered = errors <= half_width
            detail = estimates.assign(
                scenario=scenario, method=method, half_width=half_width,
                lower=estimates["predicted"] - half_width,
                upper=estimates["predicted"] + half_width, covered=covered,
            )
            predictions.append(detail)
            for regime in ("all", *sorted(detail["regime"].unique())):
                mask = np.ones(len(detail), dtype=bool) if regime == "all" else (
                    detail["regime"].to_numpy() == regime
                )
                stats = coverage_statistics(
                    covered[mask], detail.loc[mask, "market_id"], half_width[mask],
                    bootstrap["replicates"], bootstrap["seed"],
                )
                is_calibrated = method in calibrated
                minimum = criteria["uncertainty"]["minimum_empirical_coverage"]
                coverage.append({
                    "scenario": scenario, "regime": regime, "method": method,
                    "calibrated": is_calibrated,
                    "nominal_coverage": nominal if is_calibrated else np.nan,
                    **stats,
                    "passed_coverage": (
                        stats["market_group_coverage"] >= minimum
                        and stats["contract_coverage"] >= minimum
                    ) if is_calibrated else None,
                })
        ranks.extend(_rank_diagnostics(
            estimates, flag_thresholds, criteria["valuation"]["p95_absolute_spot_normalised"],
            scenario=scenario,
        ))

    return {
        "interval_calibration": pd.DataFrame(calibration_rows),
        "uncertainty_coverage": pd.DataFrame(coverage),
        "uncertainty_predictions": pd.concat(predictions, ignore_index=True),
        "uncertainty_rank_diagnostics": pd.DataFrame(ranks),
    }
