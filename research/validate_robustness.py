from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.data import generate_partition, load_yaml
from derivatives_validation.estimation import load_candidates
from derivatives_validation.explainability import evaluate_explanations
from derivatives_validation.provenance import write_stage_manifest
from derivatives_validation.stress import evaluate_stress
from research.validate_valuation import verified_partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate explanations and stressed pricing.")
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/robustness"))
    parser.add_argument("--skip-explanations", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    holdout = verified_partition(args.data, args.models, args.config_dir)
    train = pd.read_csv(args.data / "train.csv")
    models = load_candidates(args.models)
    bounds = load_yaml(args.config_dir / "market_parameters.yaml")
    generation = load_yaml(args.config_dir / "data_generation.yaml")
    stress = load_yaml(args.config_dir / "stress_scenarios.yaml")
    design = load_yaml(args.config_dir / "validation_design.yaml")
    criteria = load_yaml(args.config_dir / "validation_criteria.yaml")
    base = generate_partition(
        bounds, "stress", stress["market_count"], stress["contracts_per_market"],
        generation["seeds"]["stress"],
    )
    with threadpool_limits(limits=2):
        tables = evaluate_stress(models, base, bounds, stress, design, criteria)
        if not args.skip_explanations:
            explanation = load_yaml(args.config_dir / "explainability_specifications.yaml")
            tables.update(evaluate_explanations(models, train, holdout, bounds, explanation))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    write_stage_manifest(args.output, args.data, args.models, args.config_dir, list(tables))
    print(tables["stress_accuracy"].query("regime == 'all' and option_type == 'call'")[
        ["scenario", "model", "mae_spot", "p95_absolute_spot", "passed_stress_p95"]
    ].to_string(index=False))
    print(f"Saved robustness and interpretation evidence to {args.output}")


if __name__ == "__main__":
    main()
