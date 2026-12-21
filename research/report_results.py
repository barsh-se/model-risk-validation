from __future__ import annotations

import argparse
from pathlib import Path

from derivatives_validation.reporting import save_research_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish research summaries, figures and report.")
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--models", type=Path, default=Path("models/demo"))
    parser.add_argument("--remediated-models", type=Path, default=Path("models/remediation"))
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--prior-outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--elapsed-seconds", type=float)
    args = parser.parse_args()
    report = save_research_report(
        args.data, args.models, args.remediated_models, args.config_dir,
        args.prior_outputs, args.output, args.reports, elapsed_seconds=args.elapsed_seconds,
    )
    print(f"Saved research evidence to {args.output} and {report}")


if __name__ == "__main__":
    main()
