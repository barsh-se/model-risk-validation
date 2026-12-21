from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.estimation import load_candidates
from derivatives_validation.materiality import evaluate_materiality, fixed_option_book
from derivatives_validation.model_risk import risk_register
from derivatives_validation.provenance import verify_stage_manifest, write_stage_manifest
from derivatives_validation.stress import parameter_regime, scenario_frames
from derivatives_validation.uncertainty import evaluate_uncertainty
from research.validate_valuation import verified_partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess model uncertainty and financial impact.")
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--prior-outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/materiality"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    calibration = verified_partition(args.data, args.models, args.config_dir, "calibration")
    holdout = verified_partition(args.data, args.models, args.config_dir, "holdout")
    models = load_candidates(args.models)
    bounds = load_yaml(args.config_dir / "market_parameters.yaml")
    generation = load_yaml(args.config_dir / "data_generation.yaml")
    specifications = load_yaml(args.config_dir / "model_specifications.yaml")
    stress = load_yaml(args.config_dir / "stress_scenarios.yaml")
    design = load_yaml(args.config_dir / "validation_design.yaml")
    criteria = load_yaml(args.config_dir / "validation_criteria.yaml")
    sensitivity = load_yaml(args.config_dir / "sensitivity_specifications.yaml")
    book = fixed_option_book(
        holdout, load_yaml(args.config_dir / "materiality_specifications.yaml"),
        generation["seeds"]["portfolio"],
    )
    base = generate_partition(
        bounds, "stress", stress["market_count"], stress["contracts_per_market"],
        generation["seeds"]["stress"],
    )
    evaluation = [("holdout", holdout)]
    for frame in scenario_frames(base, stress):
        regime = parameter_regime(frame, bounds, stress["boundary_fraction"])
        evaluation.append((frame["scenario"].iloc[0], frame.assign(regime=regime)))

    with threadpool_limits(limits=2):
        tables = evaluate_uncertainty(
            models, calibration, evaluation, specifications, criteria, design["bootstrap"]
        )
        tables.update(evaluate_materiality(models, book, stress, sensitivity, criteria))
    prior = args.prior_outputs
    for stage in ("valuation", "sensitivities", "robustness"):
        verify_stage_manifest(prior / stage, args.data, args.models, args.config_dir)
    tables["model_risk_register"] = risk_register(
        pd.read_csv(prior / "valuation/valuation_acceptance.csv"),
        pd.read_csv(prior / "sensitivities/sensitivity_acceptance.csv"),
        pd.read_csv(prior / "robustness/stress_accuracy.csv"),
        tables["uncertainty_coverage"], tables["portfolio_materiality"],
        tables["aggregate_greeks"], pd.read_csv(prior / "sensitivities/hedging_summary.csv"),
        criteria,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    write_stage_manifest(args.output, args.data, args.models, args.config_dir, list(tables))
    print(tables["uncertainty_coverage"].query("regime == 'all'")[
        ["scenario", "method", "contract_coverage", "market_group_coverage",
         "mean_interval_width_spot"]
    ].to_string(index=False))
    print(tables["portfolio_materiality"].query("scenario == 'book_base'")[
        ["model", "gross_underlying_notional", "net_valuation_error",
         "gross_absolute_valuation_error", "absolute_net_error_over_notional"]
    ].to_string(index=False))
    print(f"Saved uncertainty, materiality and risk findings to {args.output}")


if __name__ == "__main__":
    main()
