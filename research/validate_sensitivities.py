from __future__ import annotations

import argparse
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.data import load_yaml
from derivatives_validation.estimation import load_candidates
from derivatives_validation.hedging import delta_hedging_experiment
from derivatives_validation.provenance import write_stage_manifest
from derivatives_validation.sensitivity_validation import (
    evaluate_sensitivities,
    sensitivity_sample,
)
from research.validate_valuation import verified_partition


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate financial sensitivities and hedges.")
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/sensitivities"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    holdout = verified_partition(args.data, args.models, args.config_dir)
    models = load_candidates(args.models)
    specification = load_yaml(args.config_dir / "sensitivity_specifications.yaml")
    criteria = load_yaml(args.config_dir / "validation_criteria.yaml")
    sample = sensitivity_sample(holdout, specification)
    with threadpool_limits(limits=2):
        tables = evaluate_sensitivities(models, sample, specification, criteria)
        detail, summary = delta_hedging_experiment(
            sample, tables["greek_predictions"], specification["hedging"]["spot_shocks"]
        )
    tables["hedging_scenarios"] = detail
    tables["hedging_summary"] = summary
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    write_stage_manifest(args.output, args.data, args.models, args.config_dir, list(tables))
    print(tables["sensitivity_acceptance"].to_string(index=False))
    print(summary.to_string(index=False))
    print(f"Saved sensitivity and hedging evidence to {args.output}")


if __name__ == "__main__":
    main()
