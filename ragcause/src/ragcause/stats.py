"""A rate with its confidence interval."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials.

    It behaves at the extremes where the usual plus-or-minus interval does
    not: 0 of 10 gives an upper bound near 28%, not 0%.
    """
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k must be between 0 and n, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Rate:
    """``k`` cases out of ``n``, with a 95% Wilson interval."""

    k: int
    n: int

    @property
    def value(self) -> Optional[float]:
        return self.k / self.n if self.n else None

    @property
    def interval(self) -> Tuple[float, float]:
        return wilson(self.k, self.n)

    def to_dict(self) -> Dict[str, Any]:
        low, high = self.interval
        return {"value": self.value, "low": low, "high": high, "k": self.k, "n": self.n}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Rate:
        return cls(k=int(d["k"]), n=int(d["n"]))

    def __str__(self) -> str:
        if not self.n:
            return "no cases"
        low, high = self.interval
        return f"{self.value:.0%} ({self.k}/{self.n}, 95% interval {low:.0%} to {high:.0%})"
