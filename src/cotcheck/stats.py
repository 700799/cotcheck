"""Statistics for comparing results: clustered and paired intervals, exact tests."""
from __future__ import annotations

import math
import operator
import random
from typing import Dict, Hashable, Iterable, List, Sequence, Tuple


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


def effective_count(outcomes: Iterable[Tuple[Hashable, bool]]) -> Tuple[int, int]:
    """``(k, n)`` for an interval when questions were asked more than once.

    ``outcomes`` holds ``(question, yes_or_no)`` for every run. Repeats of one
    question tend to agree, so ten repeats are worth far less than ten new
    questions. This measures how much they agree (the intraclass correlation,
    ANOVA estimator) and shrinks ``n`` by Kish's design effect. With no repeats
    it returns the plain counts; when repeats always agree, one per question.
    """
    groups: Dict[Hashable, List[bool]] = {}
    for key, value in outcomes:
        groups.setdefault(key, []).append(bool(value))
    total, questions = sum(len(g) for g in groups.values()), len(groups)
    yes = sum(sum(g) for g in groups.values())
    if total == questions:
        return yes, total
    rate, same = yes / total, 1.0          # one question, or no variation: assume full agreement
    if questions > 1 and 0 < rate < 1:
        between = sum(len(g) * (sum(g) / len(g) - rate) ** 2 for g in groups.values()) / (questions - 1)
        within = sum(sum(g) * (1 - sum(g) / len(g)) for g in groups.values()) / (total - questions)
        size = (total - sum(len(g) ** 2 for g in groups.values()) / total) / (questions - 1)
        same = min(1.0, max(0.0, (between - within) / (between + (size - 1) * within)))
    per_question = sum(len(g) ** 2 for g in groups.values()) / total
    n = max(1, round(total / (1 + (per_question - 1) * same)))
    return round(rate * n), n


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


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> Tuple[float, float, float]:
    """``k2/n2 - k1/n1`` with Newcombe's score interval for two independent proportions.

    It treats runs as independent. When questions were repeated, pass counts
    from ``effective_count``.
    """
    from .metrics import wilson_interval

    return interval_diff((k1 / n1, *wilson_interval(k1, n1, z)), (k2 / n2, *wilson_interval(k2, n2, z)))


def interval_diff(
    old: Tuple[float, float, float], new: Tuple[float, float, float], agreement: float = 0.0
) -> Tuple[float, float, float]:
    """``new - old`` with an interval built from the interval of each.

    Both arguments are ``(estimate, low, high)``. ``agreement`` is the
    correlation between the two measurements, and is 0 for separate runs.
    """
    (p1, l1, u1), (p2, l2, u2) = old, new
    diff = p2 - p1

    def reach(a: float, b: float) -> float:
        return math.sqrt(max(0.0, a * a - 2 * agreement * a * b + b * b))

    return diff, diff - reach(p2 - l2, u1 - p1), diff + reach(u2 - p2, p1 - l1)


def paired_change(old: Sequence[float], new: Sequence[float], seed: int = 0) -> Dict[str, float]:
    """The change between two measurements of the same prompts, in the same order.

    Values are 0 or 1 for a prompt asked once, or the share of its repeats.
    Pairing removes the differences between prompts, which both versions share,
    so a real change shows up sooner.

    Returns ``n``, ``diff``, ``low``, ``high`` and ``p``. For 0/1 values these
    are Newcombe's (1998) paired score interval, method 10, and the exact
    McNemar test. For shares they are a bootstrap and a sign-flip test, both
    over prompts.
    """
    if len(old) != len(new):
        raise ValueError("paired values must have the same length")
    if not old:
        raise ValueError("no values given")
    n = len(old)
    if all(v in (0, 1) for v in (*old, *new)):
        from .metrics import wilson_interval

        both = sum(1 for x, y in zip(old, new) if x and y)
        k1, k2 = int(sum(old)), int(sum(new))
        neither = n - k1 - k2 + both
        product = both * neither - (k2 - both) * (k1 - both)
        if product > 0:                             # Newcombe's continuity correction
            product = max(0.0, product - n / 2)
        spread = math.sqrt(k1 * (n - k1) * k2 * (n - k2))
        agreement = product / spread if spread else 0.0
        diff, low, high = interval_diff(
            (k1 / n, *wilson_interval(k1, n)), (k2 / n, *wilson_interval(k2, n)), agreement)
        p = mcnemar_exact([bool(v) for v in old], [bool(v) for v in new])
        return {"n": n, "diff": diff, "low": low, "high": high, "p": p}
    rng, draws = random.Random(seed), 2000
    changes = [y - x for x, y in zip(old, new)]
    means = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(draws))
    # If the versions were alike, each prompt's change could as well have gone the other way.
    moved = [c for c in changes if c]
    target = abs(sum(moved)) - 1e-9
    extreme = sum(abs(sum(map(operator.mul, moved, rng.choices((-1, 1), k=len(moved))))) >= target for _ in range(draws))
    return {"n": n, "diff": sum(changes) / n, "low": means[int(0.025 * (draws - 1))],
            "high": means[int(0.975 * (draws - 1))], "p": (extreme + 1) / (draws + 1)}


def stratified_rate(groups: Sequence[Tuple[int, int, int]], z: float = 1.96) -> Tuple[float, float, float]:
    """A rate over groups that were sampled at different rates: ``(estimate, low, high)``.

    Each group is ``(size, checked, found)``: how many runs it holds, how many
    were checked by hand, and how many of those had the property. The estimate
    weights each group by its size, so checking more of one group than another
    does not bias it.

    The interval adds up two doubts. Within a group, the unread runs may differ
    from the read ones: that is the group's Wilson interval, and it is zero for a
    group read in full. Beyond the runs, new prompts could fall into the groups
    in other shares: that is the Wilson interval of the whole rate.
    """
    from .metrics import wilson_interval

    groups = [g for g in groups if g[0] > 0]
    if not groups:
        raise ValueError("no runs given")
    for size, checked, found in groups:
        if not 0 <= found <= checked <= size:
            raise ValueError("each group needs 0 <= found <= checked <= size")
        if not checked:
            raise ValueError("every group needs at least one checked run")
    total = sum(size for size, _, _ in groups)
    estimate = sum(size / total * found / checked for size, checked, found in groups)
    low, high = wilson_interval(estimate * total, total, z)
    below, above = (estimate - low) ** 2, (high - estimate) ** 2
    for size, checked, found in groups:
        unread = 1 - checked / size                      # finite population correction
        bottom, top = wilson_interval(found, checked, z)
        below += unread * (size / total * (found / checked - bottom)) ** 2
        above += unread * (size / total * (top - found / checked)) ** 2
    return estimate, max(0.0, estimate - math.sqrt(below)), min(1.0, estimate + math.sqrt(above))


def runs_to_detect(gap: float, base: float = 0.5, power_z: float = 0.8416, z: float = 1.96) -> int:
    """Runs needed per model to detect a change of ``gap`` from ``base`` (80% power, 5% level)."""
    if not 0 < gap < 1 or not 0 <= base <= 1:
        raise ValueError("gap must be in (0, 1) and base in [0, 1]")
    other = base - gap if base - gap >= 0 else base + gap
    if other > 1:
        raise ValueError("base and gap leave no room for a second rate")
    mean = (base + other) / 2
    top = z * math.sqrt(2 * mean * (1 - mean)) + power_z * math.sqrt(base * (1 - base) + other * (1 - other))
    return math.ceil(top ** 2 / gap ** 2)
