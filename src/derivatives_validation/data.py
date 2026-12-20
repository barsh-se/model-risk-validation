from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import qmc

from .contracts import EuropeanOption
from .market import MarketState
from .pricing import heston_price

MARKET_FIELDS = tuple(field.name for field in fields(MarketState))
CONTRACT_FIELDS = ("strike_over_spot", "maturity")
FEATURE_FIELDS = (*MARKET_FIELDS, *CONTRACT_FIELDS)
# Each group describes a distinct market. Contract characteristics vary within the group.
PARTITIONS = ("train", "development", "calibration", "holdout", "confirmation")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}.")
    return value


def _sample(bounds: dict, names: tuple[str, ...], count: int, seed: int) -> np.ndarray:
    limits = np.asarray([bounds[name] for name in names], dtype=float)
    if count < 1 or limits.shape != (len(names), 2) or not np.isfinite(limits).all():
        raise ValueError("Invalid parameter bounds or sample size.")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Each sampling interval must have positive width.")
    unit = qmc.LatinHypercube(d=len(names), seed=seed).random(count)
    return qmc.scale(unit, limits[:, 0], limits[:, 1])


def generate_partition(
    bounds: dict,
    partition: str,
    n_markets: int,
    contracts_per_market: int,
    seed: int,
    *,
    order: int = 512,
    cutoff: float = 500.0,
) -> pd.DataFrame:
    """Generate market groups and independently stratified option contracts."""
    if partition not in (*PARTITIONS, "stress") or contracts_per_market < 1:
        raise ValueError("Invalid partition or contract count.")
    market_stream, contract_stream = np.random.SeedSequence(seed).spawn(2)
    market_seed = int(market_stream.generate_state(1)[0])
    rng = np.random.default_rng(contract_stream)
    markets = _sample(bounds, MARKET_FIELDS, n_markets, market_seed)
    records = []
    for index, values in enumerate(markets):
        parameters = dict(zip(MARKET_FIELDS, values, strict=True))
        market = MarketState(**parameters)
        contract_seed = int(rng.integers(0, 2**32))
        contracts = _sample(bounds, CONTRACT_FIELDS, contracts_per_market, contract_seed)
        for number, (moneyness, maturity) in enumerate(contracts):
            strike = market.spot * moneyness
            call = EuropeanOption(strike, maturity)
            put = EuropeanOption(strike, maturity, "put")
            call_price = heston_price(call, market, order, cutoff)
            put_price = heston_price(put, market, order, cutoff)
            records.append(
                {
                    "partition": partition,
                    "market_id": f"{partition}-{index:06d}",
                    "contract_id": f"{partition}-{index:06d}-{number:03d}",
                    **parameters,
                    "strike": strike,
                    "strike_over_spot": moneyness,
                    "maturity": maturity,
                    "feller_margin": market.feller_margin,
                    "call_price": call_price,
                    "put_price": put_price,
                    "normalised_call": call_price / market.spot,
                }
            )
    return pd.DataFrame.from_records(records)


def quality_summary(frame: pd.DataFrame, tolerance: float = 1e-7) -> dict[str, float | int]:
    """Quantify numerical and financial integrity of synthetic reference prices."""
    if frame.empty:
        raise ValueError("Cannot assess an empty dataset.")
    numeric = frame.select_dtypes(include="number")
    nonfinite = int((~np.isfinite(numeric.to_numpy())).sum())
    spot = frame["spot"]
    prepaid = spot * np.exp(-frame["dividend"] * frame["maturity"])
    strike_pv = frame["strike"] * np.exp(-frame["rate"] * frame["maturity"])
    parity = frame["call_price"] - frame["put_price"] - prepaid + strike_pv
    call = frame["call_price"]
    put = frame["put_price"]
    violations = np.maximum.reduce([
        np.maximum(prepaid - strike_pv, 0) - call, call - prepaid,
        np.maximum(strike_pv - prepaid, 0) - put, put - strike_pv,
        np.zeros(len(frame)),
    ]) / spot
    return {
        "contracts": len(frame),
        "markets": frame["market_id"].nunique(),
        "duplicate_contract_ids": int(frame["contract_id"].duplicated().sum()),
        "nonfinite_values": nonfinite,
        "bound_violations": int((violations > tolerance).sum()),
        "max_bound_error": float(violations.max()),
        "max_parity_error": float((parity.abs() / spot).max()),
        "negative_feller_fraction": float((frame["feller_margin"] < 0).mean()),
    }


def validate_partitions(partitions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check group separation, finite labels and no-arbitrage integrity."""
    seen_ids: set[str] = set()
    seen_markets: set[tuple] = set()
    rows = []
    for name, frame in partitions.items():
        if set(frame["partition"]) != {name}:
            raise ValueError(f"Partition label mismatch in {name}.")
        ids = set(frame["market_id"])
        if seen_ids & ids:
            raise ValueError(f"Market identifier leakage in {name}.")
        unique_markets = frame.loc[:, MARKET_FIELDS].drop_duplicates()
        configurations = set(unique_markets.itertuples(index=False, name=None))
        if seen_markets & configurations or len(configurations) != len(ids):
            raise ValueError(f"Duplicate or shared market configurations in {name}.")
        group_counts = frame.groupby("market_id")[list(MARKET_FIELDS)].nunique()
        if (group_counts > 1).any().any():
            raise ValueError(f"Inconsistent inputs within market groups in {name}.")
        seen_ids.update(ids)
        seen_markets.update(configurations)
        quality = quality_summary(frame)
        if (
            quality["duplicate_contract_ids"] or quality["nonfinite_values"]
            or quality["bound_violations"] or quality["max_parity_error"] > 1e-7
        ):
            raise ValueError(f"Reference data failed quality checks: {name}: {quality}")
        rows.append({"partition": name, **quality})
    return pd.DataFrame(rows)


def parameter_coverage(partitions: dict[str, pd.DataFrame], bounds: dict) -> pd.DataFrame:
    """Report empirical range coverage against the declared sampling intervals."""
    rows = []
    for name, frame in partitions.items():
        for feature in FEATURE_FIELDS:
            values = frame[feature]
            low, high = bounds[feature]
            rows.append(
                {
                    "partition": name, "parameter": feature,
                    "sample_min": values.min(), "sample_max": values.max(),
                    "sample_mean": values.mean(), "sample_std": values.std(),
                    "range_coverage": (values.max() - values.min()) / (high - low),
                    "outside_declared_range": int(((values < low) | (values > high)).sum()),
                }
            )
    return pd.DataFrame(rows)
