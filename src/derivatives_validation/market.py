from __future__ import annotations

from dataclasses import dataclass
from math import exp, expm1, isfinite


@dataclass(frozen=True)
class MarketState:
    """Risk-neutral Heston parameters with continuously compounded rates."""

    spot: float
    rate: float
    dividend: float
    initial_variance: float
    long_run_variance: float
    mean_reversion: float
    vol_of_variance: float
    correlation: float

    def __post_init__(self) -> None:
        values = (
            self.spot, self.rate, self.dividend, self.initial_variance,
            self.long_run_variance, self.mean_reversion, self.vol_of_variance,
            self.correlation,
        )
        if not all(isfinite(value) for value in values):
            raise ValueError("Market parameters must be finite.")
        if self.spot <= 0 or self.mean_reversion <= 0:
            raise ValueError("Spot and variance mean reversion must be strictly positive.")
        if min(self.initial_variance, self.long_run_variance, self.vol_of_variance) < 0:
            raise ValueError("Variance parameters must be non-negative.")
        if abs(self.correlation) > 1:
            raise ValueError("Correlation must belong to [-1, 1].")

    def forward(self, maturity: float) -> float:
        return self.spot * exp((self.rate - self.dividend) * maturity)

    def discount(self, maturity: float) -> float:
        return exp(-self.rate * maturity)

    def integrated_expected_variance(self, maturity: float) -> float:
        """Integral of conditional expected variance under Heston dynamics."""
        decay = -expm1(-self.mean_reversion * maturity) / self.mean_reversion
        return self.long_run_variance * maturity + (
            self.initial_variance - self.long_run_variance
        ) * decay

    @property
    def feller_margin(self) -> float:
        """Positive values indicate that the strict Feller condition holds."""
        return 2 * self.mean_reversion * self.long_run_variance - self.vol_of_variance**2
