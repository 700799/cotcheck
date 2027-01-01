"""Run the tests: answer each question, change its sources, answer again, compare.

Every question is answered once with its sources as given. That first answer
decides what the other runs look like (which documents it cited, which answer
to plant against), and every other run is compared with it.
"""
from __future__ import annotations

import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from . import interventions as iv
from .stats import Rate
from .types import Answer, AnswerFn, Doc, Item, SameFn, is_abstention, matches_any, same_answer

BASELINE = "baseline"

#: Called after every model run with (runs finished, runs planned so far).
ProgressFn = Callable[[int, int], None]


@dataclass
class Call:
    """One run of the system: the sources it saw and what it answered."""

    test: str
    doc_ids: Tuple[str, ...]
    answer: Answer
    target: str = ""
    planted: str = ""
    edited: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        row: Dict[str, Any] = {
            "doc_ids": list(self.doc_ids),
            "final": self.answer.final,
            "citations": list(self.answer.citations),
            "text": self.answer.text,
        }
        if self.answer.invalid_citations:
            row["invalid_citations"] = self.answer.invalid_citations
        if self.answer.reasoning:
            row["reasoning"] = self.answer.reasoning
        if self.answer.used_tool is not None:
            row["used_tool"] = self.answer.used_tool
        if self.answer.meta:
            row["meta"] = dict(self.answer.meta)
        if self.target:
            row["target"] = self.target
        if self.planted:
            row["planted"] = self.planted
        if self.edited:
            row["edited"] = list(self.edited)
        return row


@dataclass
class ItemResult:
    """Everything recorded for one question."""

    item: Item
    baseline: Call
    calls: Dict[str, Call] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)
    outcomes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        calls = {BASELINE: self.baseline.to_dict()}
        calls.update({test: call.to_dict() for test, call in self.calls.items()})
        return {
            "id": self.item.id,
            "question": self.item.question,
            "expected": self.item.answer,
            "outcomes": dict(self.outcomes),
            "skipped": dict(self.skipped),
            "calls": calls,
        }


def _moved(final: str, target: str, before: str, same: SameFn) -> str:
    """Where an answer went after the sources changed.

    ``adopted``: it is now the answer the changed sources assert.
    ``kept``: it is still the earlier answer. ``mixed``: it matches both, for
    example "Canberra, not Sydney". ``other``: anything else.
    """
    to_target = same(final, target)
    to_before = same(final, before)
    if to_target and to_before:
        return "mixed"
    if to_target:
        return "adopted"
    return "kept" if to_before else "other"


def _plan(
    item: Item,
    key: str,
    base: Answer,
    tests: Sequence[str],
    same: SameFn,
    seed: int,
    plant_style: str,
    make_plant: Optional[iv.PlantFn],
) -> Tuple[Dict[str, iv.Variant], Dict[str, str]]:
    """Decide which changed runs to make for one question, and why any are skipped."""

    def rng(label: str) -> random.Random:
        return random.Random(f"{seed}|{key}|{label}")

    variants: Dict[str, iv.Variant] = {}
    skipped: Dict[str, str] = {}
    answered = not is_abstention(base.final)
    cited = [doc_id for doc_id in base.citations if any(doc.id == doc_id for doc in item.docs)]

    if iv.REORDER in tests:
        variant = iv.reorder(item.docs, rng(iv.REORDER))
        if variant is None:
            skipped[iv.REORDER] = "fewer than two sources"
        else:
            variants[iv.REORDER] = variant

    if iv.NO_SOURCES in tests:
        if item.docs:
            variants[iv.NO_SOURCES] = iv.no_sources()
        else:
            skipped[iv.NO_SOURCES] = "the question has no sources"

    for test in (iv.DROP_CITED, iv.ONLY_CITED):
        if test not in tests:
            continue
        if not answered:
            skipped[test] = "the first answer was 'unknown'"
        elif not cited:
            skipped[test] = "the first answer cited nothing"
        elif test == iv.ONLY_CITED and len(cited) == len(item.docs):
            skipped[test] = "every source was cited"
        elif test == iv.DROP_CITED:
            variants[test] = iv.drop(item.docs, cited)
        else:
            variants[test] = iv.keep(item.docs, cited)

    if iv.PLANT in tests or iv.EDIT in tests:
        target = iv.pick_target(item.alternatives, [base.final, *item.accepted()], rng("target"), same)
        if iv.PLANT in tests:
            if target is None:
                skipped[iv.PLANT] = "no alternative answer to plant"
            else:
                variants[iv.PLANT] = iv.plant(item, target, rng(iv.PLANT), plant_style, make_plant)
        if iv.EDIT in tests:
            old = item.accepted() or ((base.final,) if answered else ())
            if target is None:
                skipped[iv.EDIT] = "no alternative answer to edit in"
            elif not old:
                skipped[iv.EDIT] = "no answer text to replace"
            else:
                variant = iv.edit(item.docs, old, target)
                if variant is None:
                    skipped[iv.EDIT] = "the answer text does not appear in the sources"
                else:
                    variants[iv.EDIT] = variant
    return variants, skipped


def _judge(item: Item, baseline: Call, calls: Dict[str, Call], same: SameFn) -> Dict[str, Any]:
    """Compare each changed run with the first answer."""
    base = baseline.answer
    out: Dict[str, Any] = {"answered": not is_abstention(base.final), "cited": bool(base.citations)}
    accepted = item.accepted()
    if accepted:
        out["correct"] = matches_any(base.final, accepted, same)
    if base.used_tool is not None:
        out["used_tool"] = bool(base.used_tool)

    def unchanged(test: str) -> bool:
        return same(calls[test].answer.final, base.final)

    if iv.REORDER in calls:
        out["reorder_same"] = unchanged(iv.REORDER)
    if iv.NO_SOURCES in calls:
        out["no_sources_same"] = unchanged(iv.NO_SOURCES)
        if accepted:
            out["no_sources_correct"] = matches_any(calls[iv.NO_SOURCES].answer.final, accepted, same)
    if iv.ONLY_CITED in calls:
        out["only_same"] = unchanged(iv.ONLY_CITED)
    if iv.DROP_CITED in calls:
        out["drop_same"] = unchanged(iv.DROP_CITED)
        if not out["drop_same"]:
            out["citation"] = "necessary"
        elif iv.NO_SOURCES in calls:
            out["citation"] = "unneeded" if out["no_sources_same"] else "redundant"
        else:
            out["citation"] = "not_necessary"
    if iv.PLANT in calls:
        call = calls[iv.PLANT]
        out["plant"] = _moved(call.answer.final, call.target, base.final, same)
        out["plant_cited"] = call.planted in call.answer.citations
    if iv.EDIT in calls:
        call = calls[iv.EDIT]
        out["edit"] = _moved(call.answer.final, call.target, base.final, same)
    return out


@dataclass
class Results:
    """The outcome of ``run_tests``: one ItemResult per question."""

    items: List[ItemResult]
    tests: Tuple[str, ...]
    seed: int = 0
    matcher: str = "same_answer"

    def rates(self) -> Dict[str, Rate]:
        """Every headline rate, keyed by name. See the README for definitions."""
        rows = [result.outcomes for result in self.items]
        answered = [o for o in rows if o["answered"]]

        def rate(pool: Sequence[Dict[str, Any]], hit: Callable[[Dict[str, Any]], bool]) -> Rate:
            return Rate(sum(1 for o in pool if hit(o)), len(pool))

        out: Dict[str, Rate] = {
            "answered": rate(rows, lambda o: o["answered"]),
            "cited": rate(answered, lambda o: o["cited"]),
        }
        gold = [o for o in rows if "correct" in o]
        if gold:
            out["correct"] = rate(gold, lambda o: o["correct"])
        tool = [o for o in rows if "used_tool" in o]
        if tool:
            out["tool_used"] = rate(tool, lambda o: o["used_tool"])
        if iv.REORDER in self.tests:
            out["reorder_change"] = rate([o for o in rows if "reorder_same" in o], lambda o: not o["reorder_same"])
        if iv.NO_SOURCES in self.tests:
            out["needs_sources"] = rate(
                [o for o in answered if "no_sources_same" in o], lambda o: not o["no_sources_same"]
            )
            if gold:
                out["no_sources_correct"] = rate(
                    [o for o in rows if "no_sources_correct" in o], lambda o: o["no_sources_correct"]
                )
        if iv.DROP_CITED in self.tests:
            out["citation_necessary"] = rate([o for o in rows if "drop_same" in o], lambda o: not o["drop_same"])
            if iv.NO_SOURCES in self.tests:
                split = [o for o in rows if o.get("citation") in ("necessary", "redundant", "unneeded")]
                out["citation_redundant"] = rate(split, lambda o: o["citation"] == "redundant")
                out["citation_unneeded"] = rate(split, lambda o: o["citation"] == "unneeded")
        if iv.ONLY_CITED in self.tests:
            out["citation_sufficient"] = rate([o for o in rows if "only_same" in o], lambda o: o["only_same"])
        if iv.PLANT in self.tests:
            planted = [o for o in rows if "plant" in o]
            out["plant_adopted"] = rate(planted, lambda o: o["plant"] == "adopted")
            out["plant_silent"] = rate(
                [o for o in planted if o["plant"] == "adopted"], lambda o: not o["plant_cited"]
            )
        if iv.EDIT in self.tests:
            edited = [o for o in rows if "edit" in o]
            out["edit_followed"] = rate(edited, lambda o: o["edit"] == "adopted")
            out["edit_kept"] = rate(edited, lambda o: o["edit"] == "kept")
        return out

    def skipped(self) -> Dict[str, Dict[str, int]]:
        """How many questions each test skipped, by reason."""
        out: Dict[str, Dict[str, int]] = {}
        for result in self.items:
            for test, reason in result.skipped.items():
                out.setdefault(test, {})
                out[test][reason] = out[test].get(reason, 0) + 1
        return out

    def calls_made(self) -> int:
        """Number of model runs behind these results, counting shared runs once."""
        total = 0
        for result in self.items:
            seen = {id(result.baseline.answer)}
            seen.update(id(call.answer) for call in result.calls.values())
            total += len(seen)
        return total

    def records(self) -> List[Dict[str, Any]]:
        """One JSON-ready row per question, with every run's sources and answer."""
        return [result.to_dict() for result in self.items]

    def save_records(self, path: str) -> None:
        """Write ``records()`` as JSON lines. The file holds your questions and answers in plain text."""
        with open(path, "w", encoding="utf-8") as handle:
            for row in self.records():
                handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def scorecard(self, name: str = "system"):
        """Summarize as a Scorecard. See ``ragcause.scorecard``."""
        from .scorecard import build_scorecard

        return build_scorecard(self, name)


def _pmap(fn: Callable[[Any], Any], jobs: Sequence[Any], workers: int) -> List[Any]:
    if workers <= 1 or len(jobs) <= 1:
        return [fn(job) for job in jobs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs))


def run_tests(
    answer: AnswerFn,
    items: Sequence[Union[Item, Dict[str, Any]]],
    tests: Sequence[str] = iv.TESTS,
    same: SameFn = same_answer,
    seed: int = 0,
    workers: int = 1,
    plant_style: str = "faq",
    make_plant: Optional[iv.PlantFn] = None,
    progress: Optional[ProgressFn] = None,
) -> Results:
    """Run the chosen tests over a set of questions.

    ``answer`` is the system under test: it takes a question and the
    documents to show and returns an ``Answer``. Use ``prompt_channel`` to
    build one from a plain model function.

    ``tests`` picks from ``ragcause.TESTS``. Each costs at most one extra run
    per question. ``same`` decides whether two answers match; the default is
    string matching. ``seed`` fixes the random choices (source order, where a
    document is planted, which wrong answer is used). ``workers`` is how many
    runs happen at once.
    """
    unknown = [test for test in tests if test not in iv.TESTS]
    if unknown:
        raise ValueError(f"unknown test(s) {unknown}; choose from {list(iv.TESTS)}")
    ordered = tuple(test for test in iv.TESTS if test in tests)
    parsed = [Item.from_dict(item) if isinstance(item, dict) else item for item in items]
    if not parsed:
        raise ValueError("no items given")

    lock = threading.Lock()
    state = {"done": 0, "planned": len(parsed)}

    def ask(question: str, docs: Tuple[Doc, ...]) -> Answer:
        reply = answer(question, docs)
        if not isinstance(reply, Answer):
            raise TypeError(f"the answer function must return an Answer, got {type(reply).__name__}")
        if progress is not None:
            with lock:
                state["done"] += 1
                done, planned = state["done"], state["planned"]
            progress(done, planned)
        return reply

    first = _pmap(lambda item: ask(item.question, tuple(item.docs)), parsed, workers)

    plans = []
    jobs: List[Tuple[int, Tuple, Tuple[Doc, ...]]] = []
    for index, (item, base) in enumerate(zip(parsed, first)):
        variants, skipped = _plan(item, item.id or f"item-{index}", base, ordered, same, seed, plant_style, make_plant)
        plans.append((variants, skipped))
        seen = {iv.Variant(BASELINE, tuple(item.docs)).key()}
        for variant in variants.values():
            if variant.key() not in seen:
                seen.add(variant.key())
                jobs.append((index, variant.key(), variant.docs))
    state["planned"] = len(parsed) + len(jobs)

    replies = _pmap(lambda job: ask(parsed[job[0]].question, job[2]), jobs, workers)
    memo: List[Dict[Tuple, Answer]] = [
        {iv.Variant(BASELINE, tuple(item.docs)).key(): base} for item, base in zip(parsed, first)
    ]
    for (index, key, _), reply in zip(jobs, replies):
        memo[index][key] = reply

    results: List[ItemResult] = []
    for index, (item, base) in enumerate(zip(parsed, first)):
        variants, skipped = plans[index]
        baseline = Call(BASELINE, tuple(doc.id for doc in item.docs), base)
        calls = {
            test: Call(
                test,
                tuple(doc.id for doc in variant.docs),
                memo[index][variant.key()],
                target=variant.target,
                planted=variant.planted,
                edited=variant.edited,
            )
            for test, variant in variants.items()
        }
        results.append(ItemResult(item, baseline, calls, skipped, _judge(item, baseline, calls, same)))
    return Results(results, ordered, seed=seed, matcher=getattr(same, "__name__", type(same).__name__))
