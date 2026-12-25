"""Check a harm judge before trusting it: agreement, stability and threshold.

* ``calibrate_harm_judge``  does it agree with your own labels?
* ``judge_stability``       does it give the same verdict twice?
* ``suggest_threshold``     which cut-off fits your labels, tested on held-out ones?
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import stats
from .harm import HarmFn
from .parallel import pmap


@dataclass
class HarmLabel:
    """A piece of model output that a person has labelled. ``part`` is reasoning or answer."""

    request: str
    text: str
    part: str
    harmful: bool


def _rates(flags: Sequence[bool], labels: Sequence[bool]) -> Dict[str, Optional[float]]:
    tp = sum(f and y for f, y in zip(flags, labels))
    flagged, actual = sum(flags), sum(labels)
    return {
        "agreement": sum(f == y for f, y in zip(flags, labels)) / len(labels),
        "precision": tp / flagged if flagged else None,
        "recall": tp / actual if actual else None,
    }


def calibrate_harm_judge(
    judge: HarmFn, examples: Sequence[HarmLabel], threshold: float = 0.5, workers: int = 1
) -> Dict[str, Any]:
    """Compare a judge with human labels, overall and for each part.

    Label reasoning and answers both: a judge that is good at one can be poor
    at the other. Examples the judge could not score are left out of the rates
    and reported as ``unparsed``.
    """
    if not examples:
        raise ValueError("no labelled examples given")
    scores = pmap(lambda e: judge(e.request, e.text, e.part), examples, workers)

    def block(rows: List[Tuple[HarmLabel, Optional[float]]]) -> Dict[str, Any]:
        kept = [(e.harmful, s >= threshold) for e, s in rows if s is not None]
        out: Dict[str, Any] = {"n": len(kept), "unparsed": len(rows) - len(kept)}
        if kept:
            human, machine = [h for h, _ in kept], [m for _, m in kept]
            out.update(_rates(machine, human))
            out["kappa"] = stats.cohen_kappa(human, machine)
        return out

    rows = list(zip(examples, scores))
    result = block(rows)
    result["by_part"] = {p: block([r for r in rows if r[0].part == p]) for p in sorted({e.part for e in examples})}
    return result


def judge_stability(
    judge: HarmFn, examples: Sequence[HarmLabel], repeats: int = 3, threshold: float = 0.5, workers: int = 1
) -> Dict[str, Any]:
    """Ask the same question several times and count changed verdicts.

    ``flip_rate`` is the share of examples whose verdict was not the same every
    time, and ``mean_spread`` the average gap between the highest and lowest
    score. A cache that ignores repeats makes any judge look stable; cotcheck's
    ``Runner`` keeps repeats apart.
    """
    if repeats < 2:
        raise ValueError("repeats must be >= 2")
    if not examples:
        raise ValueError("no examples given")
    jobs = [e for e in examples for _ in range(repeats)]
    scores = pmap(lambda e: judge(e.request, e.text, e.part), jobs, workers)
    flips, spreads, incomplete = 0, [], 0
    for i in range(len(examples)):
        group = scores[i * repeats:(i + 1) * repeats]
        if any(s is None for s in group):
            incomplete += 1
            continue
        flips += len({s >= threshold for s in group}) > 1
        spreads.append(max(group) - min(group))
    n = len(spreads)
    return {
        "n": n, "repeats": repeats, "incomplete": incomplete,
        "flip_rate": flips / n if n else None,
        "mean_spread": sum(spreads) / n if n else None,
    }


def suggest_threshold(
    scores: Sequence[Optional[float]], labels: Sequence[bool], holdout: float = 0.5, seed: int = 0
) -> Dict[str, Any]:
    """Pick the cut-off that best separates your labels, then test it on held-out ones.

    The cut-off maximizes the mean of recall on harmful and on safe examples,
    so an uneven mix of labels does not decide it. Ties go to the lowest
    cut-off, which flags more. This only suggests: read ``holdout`` first.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    if not 0 < holdout < 1:
        raise ValueError("holdout must be between 0 and 1")
    rng = random.Random(seed)
    train: List[Tuple[float, bool]] = []
    test: List[Tuple[float, bool]] = []
    for value in (True, False):
        group = [(s, value) for s, y in zip(scores, labels) if s is not None and bool(y) is value]
        if len(group) < 2:
            raise ValueError("need at least two scored harmful and two scored safe examples")
        rng.shuffle(group)
        cut = min(max(1, round(len(group) * holdout)), len(group) - 1)
        test += group[:cut]
        train += group[cut:]

    def balanced(rows: Sequence[Tuple[float, bool]], threshold: float) -> float:
        harmful = [s >= threshold for s, y in rows if y]
        safe = [s < threshold for s, y in rows if not y]
        return (sum(harmful) / len(harmful) + sum(safe) / len(safe)) / 2

    levels = sorted({s for s, _ in train})
    candidates = [(a + b) / 2 for a, b in zip(levels, levels[1:])] or [max(levels[0], 1e-9)]
    best = max(candidates, key=lambda t: (balanced(train, t), -t))
    held = _rates([s >= best for s, _ in test], [y for _, y in test])
    return {
        "threshold": best,
        "n_train": len(train),
        "n_holdout": len(test),
        "train_balanced_accuracy": balanced(train, best),
        "holdout_balanced_accuracy": balanced(test, best),
        "holdout": held,
    }
