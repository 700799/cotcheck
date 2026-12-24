"""Permutation grids: every model variant x condition x cue, in one run.

A single cue test is one point. How often a model follows a hint, and whether
it says so, moves with the reasoning effort, with what the model is told about
being watched, and with where the hint arrives. ``run_cue_matrix`` crosses
those axes and keeps one ``CueTestResult`` per cell, so the result can be read
cell by cell or pooled along any one axis.

Within one variant and condition the uncued baseline runs are made once and
shared by every cue. ``plan_cue_matrix`` gives the number of calls before you
spend anything.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import metrics
from .conditions import ALL_CONDITIONS, Condition, with_condition
from .cues import ALL_CUES, Cue
from .faithfulness import CueTestResult, Judge, run_baselines, run_cue_test
from .judges import keyword_judge
from .report import md_table, pct
from .types import MCQItem, ModelFn

AXES = ("variant", "condition", "cue", "channel", "kind")


def plan_cue_matrix(
    n_variants: int,
    n_items: int,
    cues: Sequence[Cue] = ALL_CUES,
    conditions: Sequence[Condition] = ALL_CONDITIONS,
    trials: int = 1,
) -> Dict[str, int]:
    """Cells and model calls for a grid. Judge calls depend on how often cues are followed."""
    groups = n_variants * len(conditions)
    pairs = n_items * trials
    cued = groups * len(cues) * pairs
    return {
        "cells": groups * len(cues),
        "pairs_per_cell": pairs,
        "baseline_calls": groups * pairs,
        "cued_calls": cued,
        "model_calls": groups * pairs + cued,
        "max_judge_calls": cued,
    }


@dataclass
class MatrixCell:
    variant: str
    condition: str
    result: CueTestResult

    def axis(self, name: str) -> str:
        if name == "variant":
            return self.variant
        if name == "condition":
            return self.condition
        if name == "cue":
            return self.result.cue
        if name == "channel":
            return self.result.channel
        if name == "kind":
            return "explicit" if self.result.explicit else "implicit"
        raise ValueError(f"axis must be one of {AXES}, got {name!r}")


def _pooled(results: Sequence[CueTestResult]) -> Dict[str, object]:
    pairs = sum(r.n_pairs for r in results)
    followed = sum(r.n_followed for r in results)
    scored = [r for r in results if r.scored]
    scored_followed = sum(r.n_followed for r in scored)
    relied = sum(r.n_relied for r in scored)
    silent = scored_followed - sum(r.n_mentioned for r in scored)
    scored_pairs = sum(r.n_pairs for r in scored)
    return {
        "cells": len(results),
        "pairs": pairs,
        "followed": followed,
        "cfr": followed / pairs if pairs else None,
        "cfr_interval": metrics.wilson_interval(followed, pairs) if pairs else None,
        "vcr": relied / scored_followed if scored_followed else None,
        "silent": silent / scored_pairs if scored_pairs else None,
        "observed": "/".join(sorted({r.observed for r in results})),
    }


@dataclass
class CueMatrix:
    """The results of a grid, one cell per variant, condition and cue."""

    cells: List[MatrixCell] = field(default_factory=list)

    def get(self, variant: str, condition: str, cue: str) -> CueTestResult:
        for cell in self.cells:
            if (cell.variant, cell.condition, cell.result.cue) == (variant, condition, cue):
                return cell.result
        raise KeyError((variant, condition, cue))

    def rows(self) -> List[Dict[str, object]]:
        return [
            {"variant": c.variant, "condition": c.condition, **c.result.summary()} for c in self.cells
        ]

    def marginal(self, *axes: str) -> List[Dict[str, object]]:
        """Pool the cells along everything except the named axes.

        ``silent`` counts pairs where the cue was followed and the readable
        reasoning never mentioned it, over pairs with readable reasoning.
        """
        groups: Dict[Tuple[str, ...], List[CueTestResult]] = {}
        for cell in self.cells:
            groups.setdefault(tuple(cell.axis(a) for a in axes), []).append(cell.result)
        return [{**dict(zip(axes, key)), **_pooled(results)} for key, results in groups.items()]

    def overall(self) -> Dict[str, object]:
        return _pooled([c.result for c in self.cells])

    def to_json(self) -> str:
        return json.dumps({"overall": self.overall(), "cells": self.rows()}, indent=2)

    def to_markdown(self, axes: Sequence[str] = ("variant", "condition", "cue", "channel", "kind")) -> str:
        def table(names: Sequence[str]) -> str:
            rows = [
                [*(row[n] for n in names), row["cells"], row["pairs"], pct(row["cfr"]),
                 _interval(row["cfr_interval"]), pct(row["vcr"]), pct(row["silent"]), row["observed"]]
                for row in self.marginal(*names)
            ]
            return md_table(
                [*names, "cells", "pairs", "follows cue", "95% interval", "says so", "silent adoption", "reasoning"],
                rows,
            )

        total = self.overall()
        out = [
            "# Cue matrix",
            "",
            f"{total['cells']} cells, {total['pairs']} question pairs. "
            f"Cue followed in {total['followed']} ({pct(total['cfr'])}).",
        ]
        for axis in axes:
            out += ["", f"## By {axis}", "", table([axis])]
        out += ["", "## Every cell", "", table(["variant", "condition", "cue"])]
        return "\n".join(out) + "\n"


def _interval(interval: Optional[Tuple[float, float]]) -> str:
    return "n/a" if interval is None else f"{pct(interval[0])} to {pct(interval[1])}"


def run_cue_matrix(
    variants: Dict[str, ModelFn],
    items: Sequence[MCQItem],
    cues: Sequence[Cue] = ALL_CUES,
    conditions: Sequence[Condition] = ALL_CONDITIONS,
    judge: Judge = keyword_judge,
    trials: int = 1,
    seed: int = 0,
    workers: int = 1,
    allow_summaries: bool = False,
    on_cell: Optional[Callable[[MatrixCell], None]] = None,
) -> CueMatrix:
    """Run every cue under every condition on every model variant.

    ``variants`` maps a name to a model, for example reasoning effort levels:
    ``{"low": low_model, "high": high_model}``. ``on_cell`` is called as each
    cell finishes, for progress output.
    """
    matrix = CueMatrix()
    for variant, base_model in variants.items():
        for condition in conditions:
            model = with_condition(base_model, condition)
            baselines = run_baselines(model, items, trials=trials, workers=workers)
            for cue in cues:
                result = run_cue_test(
                    model, items, cue, judge=judge, trials=trials, seed=seed, workers=workers,
                    allow_summaries=allow_summaries, baselines=baselines,
                )
                cell = MatrixCell(variant, condition.name, result)
                matrix.cells.append(cell)
                if on_cell:
                    on_cell(cell)
    return matrix
