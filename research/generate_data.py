from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from derivatives_validation.benchmarks import benchmark_table
from derivatives_validation.data import (
    PARTITIONS,
    generate_partition,
    load_yaml,
    parameter_coverage,
    validate_partitions,
)


def generate_research_data(config_dir: Path, output: Path, profile: str) -> None:
    bounds = load_yaml(config_dir / "market_parameters.yaml")
    generation = load_yaml(config_dir / "data_generation.yaml")
    benchmarks = load_yaml(config_dir / "benchmark_specifications.yaml")
    config = generation[profile]
    seeds = generation["seeds"]
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("Separate experimental stages must have distinct seeds.")
    reference = benchmarks["quadrature"]

    partitions = {
        name: generate_partition(
            bounds, name, config[f"{name}_markets"], config["contracts_per_market"],
            seeds[name], order=reference["order"], cutoff=reference["cutoff"],
        )
        for name in PARTITIONS
    }
    quality = validate_partitions(partitions)
    coverage = parameter_coverage(partitions, bounds)
    numerical = benchmark_table(benchmarks)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in partitions.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    quality.to_csv(output / "quality_summary.csv", index=False)
    coverage.to_csv(output / "parameter_coverage.csv", index=False)
    numerical.to_csv(output / "numerical_benchmarks.csv", index=False)
    manifest = {
        "profile": profile, "seeds": seeds, "partition_sizes": {
            name: len(frame) for name, frame in partitions.items()
        },
        "config_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(config_dir.glob("*.yaml"))
        },
        "data_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(output.glob("*.csv"))
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(quality.to_string(index=False))
    print(f"Reference data and numerical benchmarks saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reference valuations and benchmarks.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--profile", choices=("demo", "full"), default="demo")
    args = parser.parse_args()
    generate_research_data(args.config_dir, args.output, args.profile)


if __name__ == "__main__":
    main()
