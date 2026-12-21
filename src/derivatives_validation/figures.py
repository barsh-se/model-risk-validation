from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

BASELINE = ["ridge", "gradient_boosted", "feedforward", "ensemble", "residual"]
CONTINUATIONS = ["residual", "unconstrained_refit", "constrained"]
NAMES = {
    "ridge": "Ridge", "gradient_boosted": "Boosted trees", "feedforward": "Feedforward",
    "ensemble": "Ensemble", "residual": "Residual", "unconstrained_refit": "Price-only refit",
    "constrained": "Constrained", "heston_reference": "Heston",
}
COLORS = {
    "ridge": "#7c8795", "gradient_boosted": "#ba6b46", "feedforward": "#447a9c",
    "ensemble": "#287e78", "residual": "#283b62", "unconstrained_refit": "#9a7940",
    "constrained": "#31856c", "heston_reference": "#6f7782",
}


def _figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    return figure


def _finish(figure: Figure, destination: Path) -> None:
    figure.savefig(destination, dpi=170, facecolor="white")
    figure.clear()


def _labels(models: list[str]) -> list[str]:
    return [NAMES.get(model, model) for model in models]


def _bar_axis(axis, models, values, ylabel, *, limit=None, log=False) -> None:
    positions = np.arange(len(models))
    colors = [COLORS[model] for model in models]
    if log:
        axis.scatter(positions, values, c=colors, s=65, zorder=3)
    else:
        axis.bar(positions, values, color=colors, width=0.65)
    axis.set_xticks(positions, _labels(models), rotation=25, ha="right")
    axis.set_ylabel(ylabel)
    if log:
        axis.set_yscale("log")
    if limit is not None:
        axis.axhline(limit, linestyle="--", color="#913e45", linewidth=1.2, label="Limit")
        axis.legend(loc="best", frameon=False, fontsize=8)
    axis.grid(axis="y", color="#d7dde3", alpha=0.7, linewidth=0.6)
    axis.set_axisbelow(True)


def valuation_figure(accuracy: pd.DataFrame, criteria: dict, destination: Path) -> None:
    frame = accuracy.query("option_type == 'call'").set_index("model").loc[BASELINE]
    figure = _figure(10, 4.2)
    left, right = figure.subplots(1, 2)
    values = frame["mae_spot"].to_numpy() * 100
    _bar_axis(
        left, BASELINE, values, "MAE (% of spot)",
        limit=criteria["valuation"]["mean_absolute_spot_normalised"] * 100,
    )
    left.errorbar(
        np.arange(len(frame)), values,
        yerr=np.stack((values - frame["mae_spot_ci_low"] * 100,
                       frame["mae_spot_ci_high"] * 100 - values)),
        fmt="none", color="#20252b", capsize=3, linewidth=1,
    )
    _bar_axis(
        right, BASELINE, frame["p95_absolute_spot"] * 100, "95th percentile error (% of spot)",
        limit=criteria["valuation"]["p95_absolute_spot_normalised"] * 100,
    )
    figure.suptitle("Holdout valuation accuracy and clustered 95% MAE intervals", fontsize=12)
    _finish(figure, destination)


def consistency_figure(table: pd.DataFrame, limit: float, destination: Path) -> None:
    checks = ["nonnegative", "lower_bound", "spot_monotonicity", "strike_monotonicity",
              "strike_convexity", "upper_bound"]
    values = table.query("option_type == 'call'").pivot(
        index="check", columns="model", values="material_frequency"
    ).loc[checks, BASELINE] * 100
    figure = _figure(8.8, 4.5)
    axis = figure.subplots()
    image = axis.imshow(
        values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=max(5, values.to_numpy().max())
    )
    axis.set_xticks(np.arange(len(BASELINE)), _labels(BASELINE), rotation=25, ha="right")
    axis.set_yticks(np.arange(len(checks)), [name.replace("_", " ") for name in checks])
    for i, row in enumerate(values.to_numpy()):
        for j, value in enumerate(row):
            color = "white" if value > values.to_numpy().max() * 0.6 else "#273039"
            axis.text(j, i, f"{value:.1f}", ha="center", va="center", color=color, fontsize=9)
    figure.colorbar(image, ax=axis, label="Material violations (%)", shrink=0.8)
    axis.set_title(
        f"Call price consistency on the holdout (acceptance limit {limit:.0%})", fontsize=11
    )
    _finish(figure, destination)


def sensitivity_figure(table: pd.DataFrame, destination: Path) -> None:
    figure = _figure(11, 4.5)
    axes = figure.subplots(1, 3)
    for axis, greek, ylabel in zip(
        axes, ("delta", "gamma", "vega"),
        ("Delta MAE", "Spot-scaled Gamma MAE", "Vega MAE / spot"), strict=True,
    ):
        frame = table.loc[
            (table["option_type"] == "call") & (table["greek"] == greek)
        ].set_index("model")
        frame = frame.loc[BASELINE]
        _bar_axis(axis, BASELINE, frame["observed"], ylabel, limit=frame["limit"].iloc[0], log=True)
    figure.suptitle("Financial sensitivity errors on the holdout (log scale)", fontsize=12)
    _finish(figure, destination)


def stress_figure(table: pd.DataFrame, limit: float, destination: Path) -> None:
    calls = table.query("option_type == 'call' and regime == 'all'")
    values = calls.pivot(
        index="scenario", columns="model", values="p95_absolute_spot"
    ).loc[calls["scenario"].drop_duplicates(), BASELINE]
    # Ratio to the limit separates error magnitude from the acceptance threshold.
    ratio = values.to_numpy() / limit
    figure = _figure(10.4, 8)
    axis = figure.subplots()
    image = axis.imshow(
        np.maximum(ratio, 0.05), aspect="auto", cmap="RdYlBu_r",
        norm=LogNorm(vmin=0.2, vmax=max(5, float(ratio.max()))),
    )
    axis.set_xticks(np.arange(len(BASELINE)), _labels(BASELINE), rotation=25, ha="right")
    scenario_labels = {
        "correlation_minus_098": "correlation -0.98",
        "correlation_plus_095": "correlation +0.95",
        "spot_down_30": "spot down 30%",
        "spot_up_30": "spot up 30%",
        "rates_up_300bp": "rates up 300 bp",
        "rates_down_400bp": "rates down 400 bp",
    }
    axis.set_yticks(
        np.arange(len(values)),
        [scenario_labels.get(name, name.replace("_", " ")) for name in values.index],
    )
    for i, row in enumerate(values.to_numpy()):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value * 100:.2f}", ha="center", va="center", fontsize=8,
                      color="#101820" if ratio[i, j] < 4 else "white")
    figure.colorbar(image, ax=axis, label="Error / acceptance limit", shrink=0.7)
    axis.set_title("Stress 95th percentile absolute pricing error (% of spot)", fontsize=12)
    _finish(figure, destination)


def uncertainty_figure(table: pd.DataFrame, minimum: float, destination: Path) -> None:
    methods = ["constant_width", "ensemble_scaled", "model_disagreement_scaled",
               "raw_1_96_ensemble_sd"]
    labels = ["Constant", "Ensemble-scaled", "Cross-model", "Raw spread"]
    scenarios = ["holdout", "combined_equity_volatility_shock"]
    figure = _figure(10.8, 4.5)
    axes = figure.subplots(1, 2)
    position = np.arange(len(methods))
    for i, (scenario, label, color) in enumerate(zip(
        scenarios, ("Holdout", "Combined shock"), ("#283b62", "#ba6b46"), strict=True
    )):
        frame = table.loc[
            (table["regime"] == "all") & (table["scenario"] == scenario)
        ].set_index("method")
        frame = frame.loc[methods]
        offset = (i - 0.5) * 0.34
        axes[0].bar(position + offset, frame["market_group_coverage"] * 100,
                    width=0.34, color=color, label=label)
        axes[1].bar(position + offset, frame["mean_interval_width_spot"] * 100,
                    width=0.34, color=color, label=label)
    axes[0].axhline(100 * minimum, color="#913e45", linestyle="--",
                    linewidth=1.2, label="Minimum")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Complete market-group coverage (%)")
    axes[1].set_ylabel("Mean interval width (% of spot)")
    for axis in axes:
        axis.set_xticks(position, labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.4)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, fontsize=8)
    figure.suptitle("Calibration coverage and interval width", fontsize=12)
    _finish(figure, destination)


def materiality_figure(table: pd.DataFrame, destination: Path) -> None:
    figure = _figure(10.5, 4.5)
    left, right = figure.subplots(1, 2)
    base = table.query("scenario == 'book_base'").set_index("model").loc[BASELINE]
    position = np.arange(len(BASELINE))
    left.bar(position - 0.18, base["net_valuation_error"].abs() / 1e3, width=0.36,
             color="#283b62", label="Absolute net error")
    left.bar(position + 0.18, base["gross_absolute_valuation_error"] / 1e3, width=0.36,
             color="#ba6b46", label="Gross absolute error")
    left.set_xticks(position, _labels(BASELINE), rotation=25, ha="right")
    left.set_ylabel("Currency units (thousands)")
    left.set_title("Initial valuation discrepancies")
    left.legend(frameon=False, fontsize=8)
    worst = table.groupby("model")["net_scenario_pnl_error"].apply(lambda x: x.abs().max())
    _bar_axis(right, BASELINE, worst.loc[BASELINE] / 1e3, "Currency units (thousands)")
    right.set_title("Largest absolute scenario P&L error")
    figure.suptitle("Financial materiality of a fixed option book", fontsize=12)
    _finish(figure, destination)


def attribution_figure(table: pd.DataFrame, local: pd.DataFrame, destination: Path) -> None:
    residual = table.query("model == 'residual'").sort_values("reference_mean_absolute_shap")
    figure = _figure(11, 4.8)
    left, right = figure.subplots(1, 2, width_ratios=(1.4, 1))
    y = np.arange(len(residual))
    left.barh(y - 0.17, residual["reference_mean_absolute_shap"] * 100, height=0.33,
              color="#7c8795", label="Heston")
    left.barh(y + 0.17, residual["mean_absolute_shap"] * 100, height=0.33,
              color="#283b62", label="Residual")
    left.set_yticks(y, residual["feature"].str.replace("_", " "))
    left.set_xlabel("Mean absolute SHAP (% of spot)")
    left.legend(frameon=False, fontsize=8)
    direction = local.loc[local["sign_evaluable"]].groupby("model")["same_sign"].mean()
    _bar_axis(right, BASELINE, direction.loc[BASELINE] * 100, "Local direction agreement (%)")
    right.set_ylim(0, 105)
    figure.suptitle("Attribution and economic response against Heston", fontsize=12)
    _finish(figure, destination)


def remediation_figure(summary: pd.DataFrame, criteria: dict, destination: Path) -> None:
    table = summary.set_index("model").loc[CONTINUATIONS]
    fields = ["mae_spot", "lower_bound_frequency", "gamma_mae", "combined_stress_p95"]
    limits = [
        criteria["valuation"]["mean_absolute_spot_normalised"],
        criteria["financial_consistency"]["violation_frequency"],
        criteria["sensitivities"]["spot_scaled_gamma_mae"],
        criteria["stress"]["p95_absolute_spot_normalised"],
    ]
    figure = _figure(9.5, 4.7)
    axis = figure.subplots()
    locations = np.arange(len(fields))
    for i, name in enumerate(CONTINUATIONS):
        axis.bar(locations + (i - 1) * 0.24, table.loc[name, fields].to_numpy() / limits,
                 color=COLORS[name], width=0.24, label=NAMES[name])
    axis.axhline(1, color="#913e45", linestyle="--", label="Acceptance limit")
    axis.set_xticks(locations, ["Price MAE", "Lower-bound violations",
                                "Scaled Gamma MAE", "Combined shock p95"])
    axis.set_ylabel("Observed error or frequency / limit")
    axis.set_title("Independent confirmation of financially constrained estimation")
    axis.legend(frameon=False, fontsize=9)
    axis.grid(axis="y", alpha=0.4)
    axis.set_axisbelow(True)
    _finish(figure, destination)


def numerical_figure(table: pd.DataFrame, destination: Path) -> None:
    calls = table.query("option_type == 'call'")
    figure = _figure(10.5, 3.8)
    axes = figure.subplots(1, calls["case"].nunique(), squeeze=False)[0]
    for axis, (name, frame) in zip(axes, calls.groupby("case", sort=False), strict=True):
        axis.errorbar(
            frame["steps"], frame["mc_minus_reference"], yerr=1.96 * frame["standard_error"],
            marker="o", color="#283b62", capsize=4,
        )
        axis.axhline(0, color="#7c8795", linestyle="--")
        axis.set_title(name.replace("_", " "), fontsize=10)
        axis.set_xlabel("Euler time steps")
        axis.set_ylabel("MC minus Heston (currency)")
        axis.grid(alpha=0.3)
    figure.suptitle("Independent Monte Carlo estimates and sampling intervals", fontsize=12)
    _finish(figure, destination)
