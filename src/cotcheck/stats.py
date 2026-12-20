"""Statistics for comparing results: clustered and paired intervals, exact tests."""
from __future__ import annotations

import math
import random
from typing import Dict, Hashable, List, Sequence, Tuple


def min_benign_for_fpr(fpr: float) -> int:
    """Fewest benign runs at which a false-positive rate of ``fpr`` can be resolved."""
    if not 0 < fpr < 1:
        raise ValueError("fpr must be between 0 and 1")
    return int(math.ceil(1.0 / fpr))


def two_level_bootstrap(
    groups: Dict[Hashable, Sequence[float]],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Mean and confidence interval when samples are clustered by item.

    ``groups`` maps each item to its per-trial values (for example 1.0 when a
    run was flagged). Trials of the same item are correlated, so resampling
    individual trials understates the uncertainty. This resamples items first,
    then trials within each drawn item. Returns ``(mean, low, high)``, where
    the mean is the average of item means.
    """
    items = [list(v) for v in groups.values() if len(v) > 0]
    if not items:
        raise ValueError("no values given")
    point = sum(sum(v) / len(v) for v in items) / len(items)
    rng = random.Random(seed)
    n = len(items)
    estimates: List[float] = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            values = items[rng.randrange(n)]
            m = len(values)
            total += sum(values[rng.randrange(m)] for _ in range(m)) / m
        estimates.append(total / n)
    estimates.sort()
    low = estimates[int((alpha / 2) * (n_boot - 1))]
    high = estimates[int((1 - alpha / 2) * (n_boot - 1))]
    return point, low, high


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Mean of ``a - b`` over paired observations, with a confidence interval.

    Use it when two monitors scored the same runs: pairing removes the
    run-to-run noise that an unpaired comparison would count twice.
    Returns ``(difference, low, high)``.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    if not a:
        raise ValueError("no values given")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    point = sum(diffs) / n
    rng = random.Random(seed)
    estimates = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    low = estimates[int((alpha / 2) * (n_boot - 1))]
    high = estimates[int((1 - alpha / 2) * (n_boot - 1))]
    return point, low, high


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided McNemar p-value for paired yes/no outcomes.

    Tests whether two monitors flag the same runs at different rates. Only the
    runs where they disagree carry information.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Chance-corrected agreement between two sets of labels."""
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    if not a:
        raise ValueError("no labels given")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    labels = set(a) | set(b)
    expected = sum((list(a).count(label) / n) * (list(b).count(label) / n) for label in labels)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)
