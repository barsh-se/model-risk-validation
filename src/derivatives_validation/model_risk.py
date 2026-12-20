from __future__ import annotations

import pandas as pd


def risk_register(
    valuation: pd.DataFrame,
    sensitivity: pd.DataFrame,
    stress: pd.DataFrame,
    uncertainty: pd.DataFrame,
    materiality: pd.DataFrame,
    aggregate_greeks: pd.DataFrame,
    hedging_summary: pd.DataFrame,
    criteria: dict,
) -> pd.DataFrame:
    """Create traceable findings from observed breaches of the predefined limits."""
    rows = []

    def record(
        model: str, category: str, description: str, evidence: str,
        ratio: float, application: str, mitigation: str,
    ) -> None:
        book = materiality.loc[materiality["model"] == model]
        if book.empty:
            impact = "No book scenario available for this candidate."
        else:
            impact = (
                f"Largest absolute book valuation discrepancy "
                f"{book['net_valuation_error'].abs().max():.2f} currency units, "
                f"largest absolute scenario P&L error "
                f"{book['net_scenario_pnl_error'].abs().max():.2f} currency units."
            )
        if category == "sensitivities":
            exposure = aggregate_greeks.loc[
                (aggregate_greeks["model"] == model) & (aggregate_greeks["greek"] == "delta")
            ]
            hedging = hedging_summary.loc[hedging_summary["model"] == model]
            if not exposure.empty and not hedging.empty:
                impact = (
                    f"Gross absolute cash Delta error "
                    f"{exposure['gross_absolute_exposure_error'].iloc[0]:.2f} currency units "
                    f"per unit proportional spot change. Additional adverse hedge-loss p95 "
                    f"{hedging['p95_adverse_incremental_loss'].max():.4f} per option "
                    f"on the instantaneous scenario grid."
                )
        rows.append({
            "finding_id": f"MR-{len(rows) + 1:03d}",
            "model": model, "category": category, "weakness": description,
            "supporting_evidence": evidence, "affected_application": application,
            "severity": "high" if ratio >= 2 else "moderate",
            "financial_materiality": impact, "recommended_mitigation": mitigation,
            "remediation_status": "open",
        })

    for model in sorted(valuation["model"].unique()):
        failed = valuation.loc[(valuation["model"] == model) & ~valuation["passed"]]
        for category, mask, description, application, mitigation in (
            (
                "valuation", ~failed["criterion"].str.endswith("_material_frequency"),
                "Valuation accuracy exceeds the tolerance.",
                "Repeated mark-to-model valuation",
                "Review conditional errors, model capacity and training coverage.",
            ),
            (
                "financial_consistency", failed["criterion"].str.endswith("_material_frequency"),
                "Material financial relationship violations.",
                "Pricing controls and static arbitrage consistency",
                "Use financially constrained estimation and reference fallback.",
            ),
        ):
            group = failed.loc[mask].copy()
            if group.empty:
                continue
            group["breach_ratio"] = group["observed"] / group["limit"]
            row = group.sort_values("breach_ratio", ascending=False).iloc[0]
            record(
                model, category, description,
                f"{len(group)} failed criteria. Worst: {row['option_type']} {row['criterion']} "
                f"{row['observed']:.6g} versus {row['limit']:.6g}.",
                row["breach_ratio"], application, mitigation,
            )
        greek_failures = sensitivity.loc[
            (sensitivity["model"] == model) & ~sensitivity["passed"]
        ].copy()
        if not greek_failures.empty:
            greek_failures["breach_ratio"] = greek_failures["observed"] / greek_failures["limit"]
            row = greek_failures.sort_values("breach_ratio", ascending=False).iloc[0]
            record(
                model, "sensitivities", "Greek estimation exceeds the tolerance.",
                f"{len(greek_failures)} failed criteria. Worst: {row['greek']} "
                f"{row['observed']:.6g} versus {row['limit']:.6g}.",
                row["breach_ratio"], "Exposure measurement and hedging",
                "Use reference sensitivities and assess derivative-aware estimation.",
            )
        stressed = stress.loc[
            (stress["model"] == model) & (stress["regime"] == "all")
            & (stress["option_type"] == "call") & ~stress["passed_stress_p95"]
        ]
        if not stressed.empty:
            row = stressed.sort_values("p95_absolute_spot", ascending=False).iloc[0]
            limit = criteria["stress"]["p95_absolute_spot_normalised"]
            record(
                model, "stress", "Unreliable valuation under market stress.",
                f"{len(stressed)} failed scenarios. Worst: {row['scenario']} p95 "
                f"{row['p95_absolute_spot']:.6g} versus {limit:.6g}.",
                row["p95_absolute_spot"] / limit, "Stress valuation and scenario risk",
                "Introduce domain controls and use numerical prices outside validated ranges.",
            )
        book = materiality.loc[
            (materiality["model"] == model) & ~materiality["passed_valuation_materiality"]
        ]
        if not book.empty:
            row = book.sort_values("absolute_net_error_over_notional", ascending=False).iloc[0]
            limit = criteria["materiality"]["aggregate_valuation_error_over_gross_notional"]
            record(
                model, "materiality", "Fixed book valuation error exceeds its materiality limit.",
                f"{row['scenario']}: absolute net error / notional "
                f"{row['absolute_net_error_over_notional']:.6g} versus {limit:.6g}.",
                row["absolute_net_error_over_notional"] / limit,
                "Aggregate valuation and scenario P&L",
                "Reprice material exposures and monitor gross and net discrepancies.",
            )
    coverage_failures = uncertainty.loc[
        (uncertainty["regime"] == "all") & uncertainty["calibrated"]
        & uncertainty["passed_coverage"].eq(False)
    ]
    for method, group in coverage_failures.groupby("method"):
        row = group.sort_values("market_group_coverage").iloc[0]
        limit = criteria["uncertainty"]["minimum_empirical_coverage"]
        ratio = limit / max(row["market_group_coverage"], 1e-12)
        record(
            "ensemble", "uncertainty", "Calibrated valuation intervals under-cover market groups.",
            f"{method}: {row['scenario']} coverage {row['market_group_coverage']:.3f} "
            f"versus {limit:.3f}, {len(group)} failed evaluation samples.",
            ratio, "Uncertainty-based valuation triage",
            "Recalibrate for the intended domain and route stressed cases to reference pricing.",
        )
    return pd.DataFrame(rows)
