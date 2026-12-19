from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

OptionType = Literal["call", "put"]


@dataclass(frozen=True)
class EuropeanOption:
    """European option with time to expiry in years and strike in currency units."""

    strike: float
    maturity: float
    option_type: OptionType = "call"

    def __post_init__(self) -> None:
        if not isfinite(self.strike) or self.strike <= 0:
            raise ValueError("Strike must be finite and strictly positive.")
        if not isfinite(self.maturity) or self.maturity < 0:
            raise ValueError("Maturity must be finite and non-negative.")
        if self.option_type not in ("call", "put"):
            raise ValueError("Option type must be call or put.")

    def payoff(self, terminal_spot: ArrayLike) -> NDArray[np.float64]:
        """Undiscounted cash payoff at maturity."""
        spot = np.asarray(terminal_spot, dtype=float)
        sign = 1.0 if self.option_type == "call" else -1.0
        return np.maximum(sign * (spot - self.strike), 0.0)
