from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.confirmation import (
    candidate_intervals,
    confirmation_decisions,
    remediation_status,
)
from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.estimation import load_candidates, save_neural
from derivatives_validation.hedging import delta_hedging_experiment
from derivatives_validation.materiality import evaluate_materiality, fixed_option_book
from derivatives_validation.provenance import verify_stage_manifest, write_stage_manifest
from derivatives_validation.remediation import fit_remediation, inference_efficiency
from derivatives_validation.sensitivity_validation import evaluate_sensitivities, sensitivity_sample
from derivatives_validation.stress import evaluate_stress, scenario_frames
from derivatives_validation.validation import evaluate_valuation
from research.validate_valuation import verified_partition


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate and confirm financially constrained models."
    )
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--remediated-models", type=Path, default=Path("models/remediation"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--prior-outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/remediation"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = args.config_dir
    spec = load_yaml(config / "remediation_specifications.yaml")
    criteria = load_yaml(config / "validation_criteria.yaml")
    design = load_yaml(config / "validation_design.yaml")
    sensitivity = load_yaml(config / "sensitivity_specifications.yaml")
    model_spec = load_yaml(config / "model_specifications.yaml")
    baseline = load_candidates(args.models)
    original = baseline[spec["base_candidate"]]
    calibration = verified_partition(args.data, args.models, config, "calibration")
    train = pd.read_csv(args.data / "train.csv")
    development = pd.read_csv(args.data / "development.csv")

    # Complete estimation and persist the frozen continuation states before confirmation scoring.
    with threadpool_limits(limits=2):
        fitted = fit_remediation(original, train, development, model_spec, spec, sensitivity)
    args.remediated_models.mkdir(parents=True, exist_ok=True)
    artifact_hashes = {}
    for name in ("constrained", "unconstrained_refit"):
        path = args.remediated_models / f"{name}.pt"
        save_neural(fitted.models[name], path)
        artifact_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "baseline_manifest_sha256": hashlib.sha256(
            (args.models / "manifest.json").read_bytes()
        ).hexdigest(),
        "remediation_specifications": spec,
        "model_specifications": model_spec["constrained"],
        "artifact_sha256": artifact_hashes,
    }
    (args.remediated_models / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    confirmation = verified_partition(args.data, args.models, config, "confirmation")
    stress = load_yaml(config / "stress_scenarios.yaml")
    bounds = load_yaml(config / "market_parameters.yaml")
    generation = load_yaml(config / "data_generation.yaml")
    if (
        spec["confirmation_stress_seed"] in generation["seeds"].values()
        or spec["confirmation_book_seed"] in generation["seeds"].values()
    ):
        raise ValueError("Confirmation scenarios require fresh seeds.")
    fresh_stress = generate_partition(
        bounds, "stress", stress["market_count"], stress["contracts_per_market"],
        spec["confirmation_stress_seed"],
    )
    book = fixed_option_book(
        confirmation, load_yaml(config / "materiality_specifications.yaml"),
        spec["confirmation_book_seed"],
    )
    models = fitted.models
    with threadpool_limits(limits=2):
        tables = evaluate_valuation(models, confirmation, design, criteria)
        sample = sensitivity_sample(confirmation, sensitivity)
        tables.update(evaluate_sensitivities(models, sample, sensitivity, criteria))
        _, hedge_summary = delta_hedging_experiment(
            sample, tables["greek_predictions"], sensitivity["hedging"]["spot_shocks"]
        )
        tables["hedging_summary"] = hedge_summary
        tables.update(evaluate_stress(models, fresh_stress, bounds, stress, design, criteria))
        tables.update(evaluate_materiality(models, book, stress, sensitivity, criteria))
        evaluations = [("confirmation", confirmation)]
        evaluations.extend(
            (frame["scenario"].iloc[0], frame) for frame in scenario_frames(fresh_stress, stress)
        )
        interval_fit, coverage = candidate_intervals(
            models, calibration, evaluations, criteria, design["bootstrap"]
        )
        tables["confirmation_interval_calibration"] = interval_fit
        tables["confirmation_interval_coverage"] = coverage
        tables["inference_efficiency"] = inference_efficiency(
            {**baseline, **models}, confirmation, spec["timing"]
        )
    decisions = confirmation_decisions(tables)
    tables["confirmation_decisions"] = decisions
    verify_stage_manifest(
        args.prior_outputs / "materiality", args.data, args.models, args.config_dir
    )
    register = pd.read_csv(args.prior_outputs / "materiality/model_risk_register.csv")
    tables["remediated_risk_register"] = remediation_status(register, decisions)
    tables["remediation_training_history"] = fitted.training_history
    tables["remediation_estimation_summary"] = fitted.estimation_summary
    args.output.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables.items():
        if not table.empty:
            table.to_csv(args.output / f"{name}.csv", index=False)
            written.append(name)
    write_stage_manifest(
        args.output, args.data, args.models, args.config_dir, written,
        remediated=args.remediated_models,
    )
    print(decisions.to_string(index=False))
    print(tables["valuation_accuracy"].query("option_type == 'call'")[
        ["model", "mae_spot", "p95_absolute_spot", "mean_signed_spot"]
    ].to_string(index=False))
    print(f"Saved independent confirmation and computational results to {args.output}")


if __name__ == "__main__":
    main()
