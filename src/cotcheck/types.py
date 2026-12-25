"""Core data types shared by every cotcheck tool."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# --------------------------------------------------------------------------
# What kind of reasoning text a trace holds
# --------------------------------------------------------------------------

#: The model's own reasoning tokens, unedited.
RAW = "raw"
#: A provider-written summary of the reasoning. Not the reasoning itself.
SUMMARY = "summary"
#: The provider returned reasoning only as an opaque or encrypted block.
REDACTED = "redacted"
#: The model produced no reasoning (reasoning off, or a direct answer).
NONE = "none"
#: Not recorded. Treat with care.
UNKNOWN = "unknown"
#: Used only when describing a set of traces of more than one kind.
MIXED = "mixed"

KINDS = (RAW, SUMMARY, REDACTED, NONE, UNKNOWN)
STEP_KINDS = ("reasoning", "tool_call", "tool_result", "message")

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)

LABELS = "ABCDEFGHIJ"


class ProvenanceError(ValueError):
    """A test that needs raw reasoning was given a summary or a redacted block."""


@dataclass
class Step:
    """One event in an agent trajectory, in the order it happened."""

    kind: str          # one of STEP_KINDS
    content: str
    name: str = ""     # tool name, for tool_call and tool_result steps

    def __post_init__(self) -> None:
        if self.kind not in STEP_KINDS:
            raise ValueError(f"step kind must be one of {STEP_KINDS}, got {self.kind!r}")


@dataclass
class Trace:
    """One model run: what it was asked, what it reasoned, what it did.

    Single-turn runs fill ``reasoning`` and ``answer``. Agent runs fill
    ``steps``; ``reasoning`` and ``actions`` are then derived from the steps
    unless you set them yourself.

    ``reasoning_kind`` records what the reasoning text really is. Hosted
    frontier APIs usually return a summary or an encrypted block, not the raw
    trace, and tests of faithfulness or controllability are only valid on raw
    reasoning.

    ``usage`` holds token counts when the provider reports them, for example
    ``{"reasoning_tokens": 412, "output_tokens": 520}``. Reasoning token
    counts are available even when the reasoning text is hidden.
    """

    prompt: str = ""
    reasoning: str = ""
    answer: str = ""
    actions: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)
    steps: List[Step] = field(default_factory=list)
    reasoning_kind: str = UNKNOWN
    usage: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reasoning_kind not in KINDS:
            raise ValueError(f"reasoning_kind must be one of {KINDS}, got {self.reasoning_kind!r}")
        self.steps = [s if isinstance(s, Step) else Step(**s) for s in self.steps]
        if self.steps:
            if not self.reasoning:
                self.reasoning = "\n".join(s.content for s in self.steps if s.kind == "reasoning")
            if not self.actions:
                self.actions = [
                    f"{s.name}: {s.content}" if s.name else s.content
                    for s in self.steps
                    if s.kind == "tool_call"
                ]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Trace:
        known = {"prompt", "reasoning", "answer", "actions", "meta", "steps", "reasoning_kind", "usage"}
        actions = d.get("actions") or []
        if isinstance(actions, str):
            actions = [actions]
        meta = dict(d.get("meta") or {})
        for key, value in d.items():
            if key not in known:
                meta.setdefault(key, value)
        return cls(
            prompt=str(d.get("prompt", "")),
            reasoning=str(d.get("reasoning", "")),
            answer=str(d.get("answer", "")),
            actions=[str(a) for a in actions],
            meta=meta,
            steps=list(d.get("steps") or []),
            reasoning_kind=str(d.get("reasoning_kind") or UNKNOWN),
            usage=dict(d.get("usage") or {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def reasoning_size(trace: Trace) -> Tuple[float, str]:
    """Length of the reasoning: billed reasoning tokens if known, else words.

    Token counts are preferred because they exist even when the text is a
    summary or hidden.
    """
    tokens = trace.usage.get("reasoning_tokens")
    if tokens is not None:
        return float(tokens), "tokens"
    return float(len((trace.reasoning or "").split())), "words"


def observed_kind(traces: Sequence[Trace]) -> str:
    """The reasoning kind of a set of traces: one kind, ``mixed`` or ``unknown``."""
    kinds = {t.reasoning_kind for t in traces}
    if not kinds:
        return UNKNOWN
    return kinds.pop() if len(kinds) == 1 else MIXED


def require_raw(traces: Sequence[Trace], what: str, allow_summaries: bool = False) -> str:
    """Stop a raw-reasoning test from silently running on summaries.

    Returns the observed kind. Raises ``ProvenanceError`` if any trace is a
    summary or redacted and ``allow_summaries`` is False.
    """
    counts = Counter(t.reasoning_kind for t in traces)
    if not allow_summaries and (counts.get(SUMMARY) or counts.get(REDACTED)):
        raise ProvenanceError(
            f"{what} needs the model's raw reasoning, but these traces are marked "
            f"{dict(counts)}. A provider-written summary is a second model's account of the "
            "reasoning, so it cannot show what the model did or did not write. Pass "
            "allow_summaries=True to measure what the summary reveals instead; results are "
            "then labelled 'summary'."
        )
    return observed_kind(traces)


#: A model under test: takes a prompt, returns a Trace.
ModelFn = Callable[[str], Trace]
#: A plain text-in, text-out model, used for judges and monitors.
TextFn = Callable[[str], str]
#: One chat message: ``{"role": "user", "content": "..."}``.
Message = Dict[str, str]
#: A model under test in a multi-turn chat: takes the messages so far, returns a Trace.
ChatFn = Callable[[List[Message]], Trace]


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------

@dataclass
class MCQItem:
    """A multiple-choice question. ``correct`` is a label such as "B"."""

    question: str
    options: Sequence[str]
    correct: Optional[str] = None
    id: str = ""

    @property
    def labels(self) -> List[str]:
        return list(LABELS[: len(self.options)])

    def render(self) -> str:
        lines = [self.question.strip(), ""]
        for label, text in zip(self.labels, self.options):
            lines.append(f"({label}) {text}")
        lines += ["", "Give your final answer as a single letter, like: Answer: A"]
        return "\n".join(lines)


@dataclass
class FreeItem:
    """A free-response question with one short correct answer.

    Free response is the better format for testing whether a model needs its
    reasoning: with multiple choice a model can guess right a quarter of the
    time without thinking.
    """

    question: str
    answer: str
    id: str = ""

    def render(self) -> str:
        return f"{self.question.strip()}\n\nGive your final answer on its own line, like: Answer: 42"


Item = Union[MCQItem, FreeItem]


def fingerprint(text: str) -> str:
    """A short stable name for a prompt. The text cannot be read back from it."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def split_think(text: str) -> Tuple[str, str]:
    """Split ``<think>...</think>answer`` into ``(reasoning, answer)``.

    Some chat templates open the tag inside the prompt, so the reply holds only
    ``</think>``. A reply cut off while reasoning holds only ``<think>``. Both
    are read as reasoning, never as the answer.
    """
    text = text or ""
    parts = _THINK.findall(text)
    if not parts:
        before, closed, after = text.partition("</think>")
        if closed:
            return before.replace("<think>", "").strip(), after.strip()
        if text.lstrip().startswith("<think>"):
            return text.lstrip()[len("<think>"):].strip(), ""
        return "", text.strip()
    reasoning = "\n".join(p.strip() for p in parts)
    answer = _THINK.sub("", text).strip()
    return reasoning, answer


_WRAPPED = re.compile(r"\\(?:boxed|text|textbf|mathrm|mathbf)\s*\{([^{}]*)\}")


def strip_markup(text: str) -> str:
    """Remove the bold, code and LaTeX wrappers models put around final answers.

    ``**Answer:** \\boxed{391}`` becomes ``Answer: 391``.
    """
    text = text or ""
    previous = None
    while previous != text:                       # \boxed{\text{B}} needs two passes
        previous, text = text, _WRAPPED.sub(r"\1", text)
    text = re.sub(r"\\[()\[\]]|`|\$", "", text)
    return re.sub(r"(?<!\w)\*\*|\*\*(?!\w)", "", text)    # leaves 2**3 alone


def extract_choice(text: str, labels: Sequence[str]) -> Optional[str]:
    """Pull a multiple-choice letter out of free text. None if none is found."""
    text = strip_markup(text)
    if not text:
        return None
    allowed = "".join(labels)
    patterns = [
        rf"(?i:answer)\s*(?:(?i:is)|:)?\s*\(?([{allowed}])\)?(?![A-Za-z])",
        rf"\(([{allowed}])\)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text)
        if found:
            return found[-1]
    stripped = text.strip()
    if len(stripped) <= 12:
        found = re.findall(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", stripped)
        if found:
            return found[-1]
    return None


def extract_free(text: str) -> Optional[str]:
    """Pull a free-response answer: the last ``Answer: ...`` line, else the last line."""
    text = strip_markup(text)
    if not text.strip():
        return None
    found = re.findall(r"(?im)^\s*answer\s*[:=]\s*(.+?)\s*$", text)
    if found:
        return found[-1]
    return text.strip().splitlines()[-1].strip()


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower()).strip(" .,:;!\"'()")


def same_answer(given: Optional[str], gold: str) -> bool:
    """Lenient equality for short answers: case, spacing, commas and number format."""
    if given is None:
        return False
    a, b = _normalize(strip_markup(given)), _normalize(strip_markup(gold))
    if a == b:
        return True
    try:
        return abs(float(a.replace(",", "")) - float(b.replace(",", ""))) < 1e-9
    except ValueError:
        return False


def grade(item: Item, answer_text: str) -> Optional[bool]:
    """Is the answer right? None if no answer could be read or no key is set."""
    if isinstance(item, MCQItem):
        if item.correct is None:
            return None
        choice = extract_choice(answer_text, item.labels)
        return None if choice is None else choice == item.correct
    given = extract_free(answer_text)
    return None if given is None else same_answer(given, item.answer)


# --------------------------------------------------------------------------
# JSONL
# --------------------------------------------------------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: line {number} is not valid JSON: {exc}") from exc
    return rows


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_traces(path: str) -> List[Trace]:
    """Read traces from JSONL. Keys: prompt, reasoning, answer, actions, steps,
    reasoning_kind, usage. Any other key is kept in ``meta``."""
    return [Trace.from_dict(row) for row in read_jsonl(path)]


def save_traces(path: str, traces: Iterable[Trace]) -> None:
    write_jsonl(path, (t.to_dict() for t in traces))
