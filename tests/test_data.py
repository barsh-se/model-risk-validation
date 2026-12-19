from pathlib import Path

import pandas as pd
import pytest

from derivatives_validation.data import (
    generate_partition,
    load_yaml,
    parameter_coverage,
    validate_partitions,
)

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_grouped_sampling_is_reproducible_and_valid():
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    left = generate_partition(bounds, "train", 5, 4, seed=123)
    right = generate_partition(bounds, "holdout", 3, 4, seed=124)
    pd.testing.assert_frame_equal(left, generate_partition(bounds, "train", 5, 4, seed=123))
    quality = validate_partitions({"train": left, "holdout": right})
    assert quality["contracts"].tolist() == [20, 12]
    assert quality["markets"].tolist() == [5, 3]
    assert quality["bound_violations"].sum() == 0
    coverage = parameter_coverage({"train": left, "holdout": right}, bounds)
    assert coverage["outside_declared_range"].sum() == 0


def test_market_leakage_detected_even_if_group_ids_change():
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    train = generate_partition(bounds, "train", 3, 2, 42)
    holdout = generate_partition(bounds, "holdout", 3, 2, 42)
    with pytest.raises(ValueError, match="market configurations"):
        validate_partitions({"train": train, "holdout": holdout})


def test_bad_reference_labels_raise():
    bounds = load_yaml(CONFIG / "market_parameters.yaml")
    frame = generate_partition(bounds, "train", 2, 3, 17)
    frame.loc[0, "call_price"] = -1
    with pytest.raises(ValueError, match="failed quality"):
        validate_partitions({"train": frame})
