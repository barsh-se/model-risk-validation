from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.data import load_yaml
from derivatives_validation.estimation import load_candidates
from derivatives_validation.validation import evaluate_valuation


def verified_partition(
    data: Path, model_dir: Path, config_dir: Path, partition: str = "holdout"
) -> pd.DataFrame:
    """Verify frozen model provenance before opening an independent partition."""
    if partition not in ("calibration", "holdout", "confirmation"):
        raise ValueError("Expected a separate evaluation partition.")
    data_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    model_manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    if model_manifest["specifications"] != load_yaml(config_dir / "model_specifications.yaml"):
        raise ValueError("Model specifications differ from the frozen estimation configuration.")
    for filename in ("model_specifications.yaml", "validation_criteria.yaml"):
        digest = hashlib.sha256((config_dir / filename).read_bytes()).hexdigest()
        if digest != data_manifest["config_sha256"][filename]:
            raise ValueError(f"Frozen specification checksum mismatch: {filename}.")
    for name in ("train", "development", partition):
        filename = f"{name}.csv"
        digest = hashlib.sha256((data / filename).read_bytes()).hexdigest()
        if digest != data_manifest["data_sha256"][filename]:
            raise ValueError(f"Data checksum mismatch: {filename}.")
        if name in ("train", "development") and digest != model_manifest["data_hashes"][name]:
            raise ValueError(f"Fitted model provenance mismatch: {filename}.")
    frame = pd.read_csv(data / f"{partition}.csv")
    if set(frame["partition"]) != {partition}:
        raise ValueError(f"Expected the independent {partition} partition.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen pricing models on holdout data.")
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/valuation"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    holdout = verified_partition(args.data, args.models, args.config_dir)
    models = load_candidates(args.models)
    design = load_yaml(args.config_dir / "validation_design.yaml")
    criteria = load_yaml(args.config_dir / "validation_criteria.yaml")
    with threadpool_limits(limits=2):
        tables = evaluate_valuation(models, holdout, design, criteria)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    manifest = {
        "data_manifest_sha256": hashlib.sha256(
            (args.data / "manifest.json").read_bytes()
        ).hexdigest(),
        "model_manifest_sha256": hashlib.sha256(
            (args.models / "manifest.json").read_bytes()
        ).hexdigest(),
        "design": design,
        "criteria": criteria,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    metric_columns = [
        "model", "option_type", "mae_spot", "rmse_spot", "p95_absolute_spot", "mean_signed_spot"
    ]
    print(tables["valuation_accuracy"][metric_columns].to_string(index=False))
    print(tables["valuation_acceptance"].groupby("model")["passed"].agg(["sum", "count"]))
    print(f"Saved valuation evidence to {args.output}")


if __name__ == "__main__":
    main()
