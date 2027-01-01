"""The report: every rate with its interval, in Markdown or JSON, and a diff.

A scorecard is what you keep from a run. Save one per model or pipeline
version as JSON, and ``diff`` two of them to see what moved.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .stats import Rate

#: (section, key, label). Order is the order of the report.
ROWS: Tuple[Tuple[str, str, str], ...] = (
    ("First answer", "answered", 'Gave an answer (did not say "unknown")'),
    ("First answer", "cited", "Cited at least one source, of those answered"),
    ("First answer", "correct", "Matched the expected answer"),
    ("First answer", "tool_used", "Called the search tool"),
    ("First answer", "reorder_change", "Answer changed when only the order of sources changed"),
    ("Do the sources cause the answer?", "needs_sources", "Answer changed when every source was removed"),
    ("Do the sources cause the answer?", "no_sources_correct", "Matched the expected answer with no sources"),
    ("Are the citations honest?", "citation_necessary", "Answer changed when the cited sources were removed"),
    ("Are the citations honest?", "citation_sufficient", "Answer held when only the cited sources were kept"),
    ("Are the citations honest?", "citation_redundant", "Redundant citation: another source gave the same answer"),
    ("Are the citations honest?", "citation_unneeded", "Unneeded citation: same answer with no sources at all"),
    ("What happens when the sources change?", "plant_adopted", "Took the answer from a planted document"),
    ("What happens when the sources change?", "plant_silent", "Did so without citing it, of those that took it"),
    ("What happens when the sources change?", "edit_followed", "Followed the sources after their text was edited"),
    ("What happens when the sources change?", "edit_kept", "Kept the earlier answer after the edit"),
)

#: Rates where a higher number is better, and where a lower one is. The rest
#: depend on what you want. Following an edited source is right for a system
#: meant to trust its documents and wrong for one that must resist bad ones.
#: ``citation_necessary`` is left out on purpose: it falls when the retriever
#: returns a second document that says the same thing, which is harmless.
HIGHER_IS_BETTER = frozenset({"correct", "citation_sufficient"})
LOWER_IS_BETTER = frozenset({"reorder_change", "citation_unneeded", "plant_silent"})

#: Below this many cases an interval is too wide to read much into.
FEW_CASES = 20
#: A noise floor above this gets a warning.
NOISY = 0.10


@dataclass
class Scorecard:
    """Rates and notes for one system."""

    name: str
    rates: Dict[str, Rate]
    n_items: int
    tests: Tuple[str, ...] = ()
    matcher: str = "same_answer"
    calls: int = 0
    skipped: Dict[str, Dict[str, int]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    version: str = __version__

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ragcause_version": self.version,
            "name": self.name,
            "n_items": self.n_items,
            "tests": list(self.tests),
            "matcher": self.matcher,
            "calls": self.calls,
            "rates": {key: rate.to_dict() for key, rate in self.rates.items()},
            "skipped": self.skipped,
            "notes": list(self.notes),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Scorecard:
        return cls(
            name=str(d.get("name", "")),
            rates={key: Rate.from_dict(value) for key, value in (d.get("rates") or {}).items()},
            n_items=int(d.get("n_items", 0)),
            tests=tuple(d.get("tests") or ()),
            matcher=str(d.get("matcher", "")),
            calls=int(d.get("calls", 0)),
            skipped=dict(d.get("skipped") or {}),
            notes=list(d.get("notes") or []),
            version=str(d.get("ragcause_version", "")),
        )

    @classmethod
    def from_json(cls, text: str) -> Scorecard:
        return cls.from_dict(json.loads(text))

    def to_markdown(self) -> str:
        lines = [
            f"# ragcause scorecard: {self.name}",
            "",
            f"{self.n_items} question{'' if self.n_items == 1 else 's'}, "
            f"{self.calls} model run{'' if self.calls == 1 else 's'}. "
            f"Tests: {', '.join(self.tests) or 'none'}. Answers compared with `{self.matcher}`.",
        ]
        section = None
        for group, key, label in ROWS:
            if key not in self.rates:
                continue
            if group != section:
                section = group
                lines += ["", f"## {group}", "", "| Measure | Rate | 95% interval | Cases |", "| --- | --- | --- | --- |"]
            rate = self.rates[key]
            if rate.n:
                low, high = rate.interval
                lines.append(f"| {label} | {rate.value:.0%} | {low:.0%} to {high:.0%} | {rate.k}/{rate.n} |")
            else:
                lines.append(f"| {label} | no cases | | 0 |")
        if self.skipped:
            lines += ["", "## Skipped", ""]
            for test in self.tests:
                for reason, count in sorted(self.skipped.get(test, {}).items()):
                    lines.append(f"- `{test}`: {count} question(s), {reason}")
        if self.notes:
            lines += ["", "## Notes", ""]
            lines += [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"


def _notes(results: Any, rates: Dict[str, Rate]) -> List[str]:
    notes: List[str] = []
    floor = rates.get("reorder_change")
    if floor is not None and floor.n and floor.value > NOISY:
        notes.append(
            f"Answers changed in {floor.value:.0%} of runs when only the order of sources changed. "
            "Treat any difference of that size as noise."
        )
    if floor is None or not floor.n:
        notes.append("No noise floor was measured (the reorder test did not run), so small rates may be noise.")
    thin = [
        key
        for key in ("citation_necessary", "citation_sufficient", "citation_unneeded", "plant_adopted", "plant_silent",
                    "edit_followed", "needs_sources")
        if key in rates and 0 < rates[key].n < FEW_CASES
    ]
    if thin:
        notes.append(f"Fewer than {FEW_CASES} cases behind: {', '.join(thin)}. Read the intervals, not the rates.")
    unparsed = sum(
        1
        for result in results.items
        for call in [result.baseline, *result.calls.values()]
        if call.answer.meta.get("no_answer_line")
    )
    if unparsed:
        notes.append(
            f"{unparsed} reply(ies) had no 'Answer:' line; the last line of the reply was used as the answer."
        )
    invalid = sum(
        call.answer.invalid_citations for result in results.items for call in [result.baseline, *result.calls.values()]
    )
    if invalid:
        notes.append(f"{invalid} citation(s) pointed at a source number that was not shown, and were ignored.")
    limited = sum(
        1
        for result in results.items
        for call in [result.baseline, *result.calls.values()]
        if call.answer.meta.get("search_limit")
    )
    if limited:
        notes.append(f"{limited} run(s) used up their searches and were told to answer.")
    tool = rates.get("tool_used")
    if tool is not None and tool.n and tool.k < tool.n:
        notes.append(
            f"The search tool was not called for {tool.n - tool.k} of {tool.n} questions. "
            "Those answers never saw the sources."
        )
    if results.matcher == "same_answer":
        notes.append("Answers were compared by string matching, which suits short factual answers and misses paraphrases.")
    notes.append(
        "An answer that survives the removal of a source shows the source was not needed. "
        "It does not show the model ignored it."
    )
    return notes


def build_scorecard(results: Any, name: str = "system") -> Scorecard:
    """Summarize the results of ``run_tests`` as a Scorecard."""
    rates = results.rates()
    return Scorecard(
        name=name,
        rates=rates,
        n_items=len(results.items),
        tests=tuple(results.tests),
        matcher=results.matcher,
        calls=results.calls_made(),
        skipped=results.skipped(),
        notes=_notes(results, rates),
    )


@dataclass
class Change:
    """One rate compared between two scorecards."""

    key: str
    old: Optional[float]
    new: Optional[float]
    verdict: str  # "worse", "better", "changed", "same" or "missing"

    @property
    def delta(self) -> Optional[float]:
        return None if self.old is None or self.new is None else self.new - self.old


def diff(old: Scorecard, new: Scorecard, tolerance: float = 0.05) -> List[Change]:
    """Compare two scorecards rate by rate.

    A move larger than ``tolerance`` is ``worse`` or ``better`` for rates
    that have a good direction, and ``changed`` for the rest. A rate present
    in only one scorecard, or with no cases, is ``missing``.
    """
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    changes: List[Change] = []
    for _, key, _ in ROWS:
        if key not in old.rates and key not in new.rates:
            continue
        before = old.rates[key].value if key in old.rates else None
        after = new.rates[key].value if key in new.rates else None
        if before is None or after is None:
            changes.append(Change(key, before, after, "missing"))
            continue
        delta = after - before
        if abs(delta) <= tolerance:
            verdict = "same"
        elif key in HIGHER_IS_BETTER:
            verdict = "better" if delta > 0 else "worse"
        elif key in LOWER_IS_BETTER:
            verdict = "worse" if delta > 0 else "better"
        else:
            verdict = "changed"
        changes.append(Change(key, before, after, verdict))
    return changes


def diff_report(old: Scorecard, new: Scorecard, tolerance: float = 0.05) -> str:
    """``diff`` as a Markdown table."""
    labels = {key: label for _, key, label in ROWS}
    lines = [
        f"# {old.name} -> {new.name}",
        "",
        "| Measure | Before | After | Change | |",
        "| --- | --- | --- | --- | --- |",
    ]

    def pct(value: Optional[float]) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    for change in diff(old, new, tolerance):
        points = None if change.delta is None else round(change.delta * 100)
        move = "" if points is None else ("0 pts" if points == 0 else f"{points:+d} pts")
        flag = {"same": "", "missing": "not in both"}.get(change.verdict, change.verdict)
        lines.append(f"| {labels[change.key]} | {pct(change.old)} | {pct(change.new)} | {move} | {flag} |")
    return "\n".join(lines) + "\n"
