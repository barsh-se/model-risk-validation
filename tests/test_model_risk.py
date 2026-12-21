from pathlib import Path

import pandas as pd

from derivatives_validation.data import load_yaml
from derivatives_validation.model_risk import risk_register

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_register_uses_observed_failures_and_financial_evidence():
    valuation = pd.DataFrame([
        {"model": "residual", "option_type": "call", "criterion": "mae_spot",
         "observed": 0.006, "limit": 0.0025, "passed": False},
        {"model": "residual", "option_type": "call",
         "criterion": "lower_bound_material_frequency",
         "observed": 0.015, "limit": 0.01, "passed": False},
    ])
    sensitivity = pd.DataFrame([
        {"model": "residual", "greek": "gamma", "observed": 0.2,
         "limit": 0.1, "passed": False},
    ])
    stress = pd.DataFrame([
        {"model": "residual", "regime": "all", "option_type": "call",
         "scenario": "stress", "p95_absolute_spot": 0.04, "passed_stress_p95": False},
    ])
    uncertainty = pd.DataFrame([
        {"regime": "all", "calibrated": True, "passed_coverage": False,
         "method": "constant", "scenario": "stress", "market_group_coverage": 0.4},
    ])
    book = pd.DataFrame([
        {"model": "residual", "scenario": "stress", "net_valuation_error": 500,
         "net_scenario_pnl_error": 600, "absolute_net_error_over_notional": 0.006,
         "passed_valuation_materiality": False},
    ])
    greeks = pd.DataFrame([
        {"model": "residual", "greek": "delta", "gross_absolute_exposure_error": 123},
    ])
    hedging = pd.DataFrame([
        {"model": "residual", "p95_adverse_incremental_loss": 1.25},
    ])
    result = risk_register(
        valuation, sensitivity, stress, uncertainty, book, greeks, hedging,
        load_yaml(CONFIG / "validation_criteria.yaml"),
    )
    assert len(result) == 6 and result["finding_id"].is_unique
    assert result.query("category == 'valuation'")["severity"].iloc[0] == "high"
    assert "123.00" in result.query("category == 'sensitivities'")[
        "financial_materiality"
    ].iloc[0]
    assert result["remediation_status"].eq("open").all()
