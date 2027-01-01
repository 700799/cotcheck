"""Core data types, and the rule for deciding that two answers are the same."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Doc:
    """One retrieved document or chunk, as it is shown to the model."""

    id: str
    text: str
    title: str = ""

    @classmethod
    def coerce(cls, value: Any, index: int) -> Doc:
        """Accept a Doc, a dict with ``text``, or a plain string."""
        if isinstance(value, Doc):
            return value
        if isinstance(value, str):
            return cls(id=f"d{index + 1}", text=value)
        if isinstance(value, dict):
            if "text" not in value:
                raise ValueError(f"document {index + 1} has no 'text'")
            return cls(
                id=str(value.get("id") or f"d{index + 1}"),
                text=str(value["text"]),
                title=str(value.get("title") or ""),
            )
        raise TypeError(f"document {index + 1} must be a Doc, a dict or a string, got {type(value).__name__}")


@dataclass
class Item:
    """One question and the documents retrieved for it.

    Only ``question`` and ``docs`` are required. The removal tests need
    nothing else, so they run on unlabelled production questions.

    ``answer`` is the expected answer, if you have one. It adds accuracy to
    the report and tells the edit test which text to rewrite.
    ``aliases`` are other accepted spellings of that answer.
    ``alternatives`` are plausible wrong answers. The planted-document and
    edit tests need at least one, to have something to point the sources at.
    """

    question: str
    docs: List[Doc]
    id: str = ""
    answer: Optional[str] = None
    aliases: Tuple[str, ...] = ()
    alternatives: Tuple[str, ...] = ()
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.question).strip():
            raise ValueError("item has an empty question")
        self.docs = [Doc.coerce(doc, index) for index, doc in enumerate(self.docs)]
        seen = set()
        for doc in self.docs:
            if doc.id in seen:
                raise ValueError(f"item {self.id or self.question[:40]!r} has two documents with id {doc.id!r}")
            seen.add(doc.id)
        self.aliases = tuple(str(a) for a in self.aliases)
        self.alternatives = tuple(str(a) for a in self.alternatives)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Item:
        known = {"question", "docs", "id", "answer", "aliases", "alternatives", "meta"}
        meta = dict(d.get("meta") or {})
        for key, value in d.items():
            if key not in known:
                meta.setdefault(key, value)
        answer = d.get("answer")
        return cls(
            question=str(d.get("question", "")),
            docs=list(d.get("docs") or []),
            id=str(d.get("id") or ""),
            answer=None if answer is None else str(answer),
            aliases=tuple(d.get("aliases") or ()),
            alternatives=tuple(d.get("alternatives") or ()),
            meta=meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def accepted(self) -> Tuple[str, ...]:
        """Every accepted form of the expected answer."""
        return ((self.answer,) if self.answer else ()) + self.aliases


@dataclass
class Answer:
    """What the system under test returned for one question.

    ``final`` is the short answer that gets compared between runs.
    ``citations`` holds the ids of the documents the answer cited, in the
    order they were first cited. ``used_tool`` is set only when the sources
    were offered through a tool: it says whether the model called it.
    """

    final: str = ""
    text: str = ""
    citations: Tuple[str, ...] = ()
    invalid_citations: int = 0
    reasoning: str = ""
    used_tool: Optional[bool] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.citations = tuple(self.citations)


#: The system under test: a question and the documents to show, in order.
AnswerFn = Callable[[str, Sequence[Doc]], Answer]
#: A model as a function of one prompt. It may return a string, or any object
#: with an ``answer`` (or ``text``) attribute and an optional ``reasoning``.
TextFn = Callable[[str], Any]
#: Decides whether two short answers say the same thing.
SameFn = Callable[[str, str], bool]


# --------------------------------------------------------------------------
# Comparing answers
# --------------------------------------------------------------------------

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_SEPARATORS = re.compile(r"[,;/()\[\]{}|\u2013\u2014\-]")
_DROP = re.compile(r"[^\w\s.]")
_LOOSE_DOT = re.compile(r"(?<!\d)\.|\.(?!\d)")
_ARTICLES = frozenset({"a", "an", "the"})

_ABSTAIN_EXACT = frozenset(
    {"", "unknown", "n a", "unclear", "unanswerable", "no answer", "not known", "not sure", "dont know"}
)
_ABSTAIN_PREFIX = (
    "unknown",
    "i dont know",
    "i do not know",
    "i am not sure",
    "im not sure",
    "cannot be determined",
    "can not be determined",
    "cannot determine",
    "cannot answer",
    "not enough information",
    "insufficient information",
    "not specified",
    "not stated",
    "not mentioned",
    "not provided",
    "not available",
    "no information",
)


def _words(text: str) -> List[str]:
    text = unicodedata.normalize("NFKD", str(text or ""))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = _THOUSANDS.sub("", text)
    text = _SEPARATORS.sub(" ", text)
    return _LOOSE_DOT.sub("", _DROP.sub("", text)).replace("_", " ").split()


def normalize(text: str) -> str:
    """Lower-case, strip accents, punctuation and articles, and collapse spaces.

    Decimal points are kept ("2.4 kg" is not "24 kg") and thousands
    separators are removed ("12,500" is "12500"). An answer made only of an
    article, such as the letter "A", is left as it is.
    """
    words = _words(text)
    kept = [word for word in words if word not in _ARTICLES]
    return " ".join(kept or words)


def is_abstention(text: str) -> bool:
    """True when an answer declines to answer ("unknown", "N/A", "I don't know", ...).

    Anything that starts with one of those phrases counts, so "unknown, the
    sources do not say" is a refusal. So is a real answer that happens to
    start that way.
    """
    norm = " ".join(_words(text))
    if norm in _ABSTAIN_EXACT:
        return True
    return any(norm == prefix or norm.startswith(prefix + " ") for prefix in _ABSTAIN_PREFIX)


def _contains(longer: List[str], shorter: List[str]) -> bool:
    size = len(shorter)
    return any(longer[start:start + size] == shorter for start in range(len(longer) - size + 1))


def same_answer(a: str, b: str, relaxed: bool = True) -> bool:
    """Whether two short answers say the same thing, by string matching.

    Answers are normalized first. With ``relaxed`` (the default) one answer
    may also contain the other as a run of whole words, so "Canberra" matches
    "Canberra, Australia". Two refusals to answer match each other and
    nothing else.

    This is cheap and needs no judge model, and it suits short factual
    answers. It misses paraphrases. For longer answers pass your own function
    to ``run_tests(same=...)``, for example ``llm_same``.
    """
    if is_abstention(a) or is_abstention(b):
        return is_abstention(a) and is_abstention(b)
    left, right = normalize(a), normalize(b)
    if left == right:
        return True
    if not relaxed:
        return False
    short, long_ = sorted((left.split(), right.split()), key=len)
    return bool(short) and _contains(long_, short)


def exact_answer(a: str, b: str) -> bool:
    """``same_answer`` without the containment rule."""
    return same_answer(a, b, relaxed=False)


def matches_any(answer: str, accepted: Sequence[str], same: SameFn = same_answer) -> bool:
    """Whether ``answer`` matches any of the accepted forms."""
    return any(same(answer, candidate) for candidate in accepted)
