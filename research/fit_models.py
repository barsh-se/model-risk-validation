from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from derivatives_validation.data import load_yaml
from derivatives_validation.estimation import fit_candidates, save_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate frozen derivative pricing specifications."
    )
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--config", type=Path, default=Path("configs/model_specifications.yaml"))
    parser.add_argument("--output", type=Path, default=Path("models/demo"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    paths = {name: args.data / f"{name}.csv" for name in ("train", "development")}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    train = pd.read_csv(paths["train"])
    development = pd.read_csv(paths["development"])
    specifications = load_yaml(args.config)
    with threadpool_limits(limits=args.threads):
        fitted = fit_candidates(train, development, specifications)
    save_candidates(fitted, args.output, hashes)
    print(fitted.development.to_string(index=False))
    print(f"Saved fitted model artifacts to {args.output}")


if __name__ == "__main__":
    main()
