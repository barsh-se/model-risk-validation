from pathlib import Path

import pytest

from derivatives_validation.benchmarks import benchmark_table, quantlib_comparison
from derivatives_validation.data import load_yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs"


def test_benchmark_records_independent_sampling_and_quadrature_evidence():
    spec = load_yaml(CONFIG / "benchmark_specifications.yaml")
    spec["cases"] = spec["cases"][:1]
    spec["monte_carlo"].update({"paths": 1024, "time_steps": [8, 16]})
    table = benchmark_table(spec)
    assert len(table) == 4
    assert table["quadrature_within_tolerance"].all()
    assert (table["standard_error"] > 0).all()
    assert set(table["steps"]) == {8, 16}
    assert set(table["option_type"]) == {"call", "put"}


def test_quantlib_cross_check_matches_maturities():
    pytest.importorskip("QuantLib")
    spec = load_yaml(CONFIG / "benchmark_specifications.yaml")
    result = quantlib_comparison(spec)
    assert len(result) == 6
    assert result["within_tolerance"].all()
    assert (result["matched_maturity_years"] == result["maturity_days"] / 365).all()
