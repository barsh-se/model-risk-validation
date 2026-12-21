from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def run_module(module: str, *arguments: str) -> None:
    """Run each research stage in a fresh process and stop on failure."""
    print(f"Running {module}", flush=True)
    subprocess.run([sys.executable, "-m", module, *arguments], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate derivative model validation research.")
    parser.add_argument("--profile", choices=("demo", "full"), default="demo")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/generated"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--remediated-model-dir", type=Path)
    parser.add_argument("--work-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--quantlib", action="store_true")
    args = parser.parse_args()

    started = perf_counter()
    models = args.model_dir or Path("models") / args.profile
    remediated = args.remediated_model_dir or Path("models") / (
        "remediation" if args.profile == "demo" else "full-remediation"
    )
    config, data, work = map(str, (args.config_dir, args.data_dir, args.work_dir))
    optional = ["--quantlib"] if args.quantlib else []
    run_module(
        "research.generate_data", "--profile", args.profile, "--config-dir", config,
        "--output", data, *optional,
    )
    run_module(
        "research.fit_models", "--data", data, "--config",
        str(args.config_dir / "model_specifications.yaml"), "--output", str(models),
    )
    common = ["--data", data, "--models", str(models), "--config-dir", config]
    for module, stage in (
        ("validate_valuation", "valuation"),
        ("validate_sensitivities", "sensitivities"),
        ("validate_robustness", "robustness"),
    ):
        run_module(f"research.{module}", *common, "--output", str(args.work_dir / stage))
    run_module(
        "research.validate_materiality", *common, "--prior-outputs", work,
        "--output", str(args.work_dir / "materiality"),
    )
    run_module(
        "research.validate_remediation", *common, "--prior-outputs", work,
        "--remediated-models", str(remediated), "--output", str(args.work_dir / "remediation"),
    )
    run_module(
        "research.report_results", "--data", data, "--models", str(models),
        "--remediated-models", str(remediated), "--config-dir", config, "--prior-outputs", work,
        "--output", str(args.output), "--reports", str(args.reports),
        "--elapsed-seconds", str(perf_counter() - started),
    )
    print(f"Research completed in {perf_counter() - started:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
