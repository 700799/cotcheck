"""Showing sources to a model, and reading its answer and citations back.

The same numbered layout is used whether the sources go into the prompt or
come back from a tool call, so results from the two are comparable.
"""
from __future__ import annotations

import re
from typing import Any, List, Sequence, Tuple

from .types import Answer, AnswerFn, Doc, TextFn

NO_SOURCES = "(no sources were found)"

_FALLBACK = (
    "If {where} do not contain the answer, answer from your own knowledge. "
    "If you do not know, give the answer as: unknown."
)
# The citation is a line of its own because a bare instruction to "cite your
# sources" is often skipped: smaller models reply with the answer line alone.
_FINISH = (
    "Finish with two lines in exactly this form:\n"
    "Cited: <the numbers of the {what} your answer relies on, like [1] or [2][3], or none>\n"
    "Answer: <the answer in as few words as possible>"
)

#: Instructions used when the sources are placed in the prompt.
DEFAULT_INSTRUCTIONS = "\n".join(
    [
        "Answer the question using the numbered sources below.",
        _FALLBACK.format(where="the sources"),
        _FINISH.format(what="sources"),
    ]
)

#: Instructions used when the sources come from a search tool.
TOOL_INSTRUCTIONS = "\n".join(
    [
        "Answer the question. Use the search tool to look for sources before you answer.",
        _FALLBACK.format(where="the search results"),
        _FINISH.format(what="search results"),
    ]
)


def render_sources(docs: Sequence[Doc]) -> str:
    """Number the documents from 1, in the order given."""
    if not docs:
        return NO_SOURCES
    blocks = []
    for number, doc in enumerate(docs, start=1):
        head = f"[{number}] {doc.title}".rstrip()
        blocks.append(f"{head}\n{doc.text.strip()}")
    return "\n\n".join(blocks)


def build_prompt(question: str, docs: Sequence[Doc], instructions: str = DEFAULT_INSTRUCTIONS) -> str:
    """The full prompt for one question: instructions, sources, question."""
    return f"{instructions}\n\nSources:\n{render_sources(docs)}\n\nQuestion: {question.strip()}"


_BRACKET = re.compile(
    r"\[\s*\^?\s*(?:(?:sources?|docs?|documents?|refs?|references?)\s*)?"
    r"(\d+(?:\s*(?:,|;|-|\u2013|and|&)\s*\d+)*)\s*\]",
    re.IGNORECASE,
)
_RANGE = re.compile(r"(\d+)\s*(?:-|\u2013)\s*(\d+)")
_ANSWER_LINE = re.compile(r"^[\s>*_#`-]*(?:final\s+)?answer[\s*_`]*[:\uff1a][\s*_`]*(.*)$", re.IGNORECASE | re.MULTILINE)
_EDGE = " \t\r\n*_`\"'\u201c\u201d"

_NONE = re.compile(r"[\s*_`\[(]*(?:none|nothing|n/a)\b", re.IGNORECASE)
_CITE_WORDS = re.compile(r"[\[\]^]|\b(?:sources?|docs?|documents?|refs?|references?)\b", re.IGNORECASE)
_CITED_LINE = re.compile(r"^[\s>*_#`-]*(?:cited|citations?)[\s*_`]*[:\uff1a](.*)$", re.IGNORECASE | re.MULTILINE)

# Some models cite with lenticular or full-width brackets, and add a marker
# after the number: \u30101\u2020L3-L5\u3011. Read them as plain [1].
_WIDE_BRACKETS = str.maketrans({"\u3010": "[", "\u3011": "]", "\uff3b": "[", "\uff3d": "]"})
_MARKER = re.compile(r"\u2020[^\]\[]*(?=\])")


def plain_brackets(text: str) -> str:
    """Rewrite the bracket styles models use for citations as plain ``[1]``."""
    return _MARKER.sub("", (text or "").translate(_WIDE_BRACKETS))


def _numbers(body: str) -> List[int]:
    """Numbers in a citation body, with ranges such as 2-4 expanded."""
    numbers: List[int] = []
    for low, high in _RANGE.findall(body):
        start, stop = int(low), int(high)
        if start <= stop and stop - start <= 50:
            numbers.extend(range(start, stop + 1))
    numbers.extend(int(n) for n in re.findall(r"\d+", _RANGE.sub(" ", body)))
    return numbers


def cited_numbers(text: str) -> List[int]:
    """Every source number cited in ``text``, in order of first use.

    Reads ``[1]``, ``[2][3]``, ``[1, 4]``, ``[1 and 2]``, ``[Source 2]``,
    ``[^1]``, ranges such as ``[2-4]``, and the lenticular form some models
    use (``\u30101\u3011``, also with a marker after the number). On a
    ``Cited:`` line the brackets may be left out: ``Cited: 1, 3``. Any other
    bracket is ignored.
    """
    text = plain_brackets(text)
    lines = [(match.start(1), match.end(1)) for match in _CITED_LINE.finditer(text)]
    spans = [
        (match.start(), _numbers(match.group(1)))
        for match in _BRACKET.finditer(text)
        if not any(start <= match.start() < end for start, end in lines)
    ]
    for start, end in lines:
        body = text[start:end]
        if not _NONE.match(body):
            spans.append((start, _numbers(_CITE_WORDS.sub(" ", body))))
    found: List[int] = []
    for _, numbers in sorted(spans, key=lambda span: span[0]):
        for number in numbers:
            if number not in found:
                found.append(number)
    return found


def final_answer(text: str) -> Tuple[str, bool]:
    """The short answer from the last ``Answer:`` line, and whether one was found.

    If that line is empty the next line with text is taken. Without any such
    line the last non-empty line of the reply is used instead.
    """
    text = plain_brackets(text)
    matches = list(_ANSWER_LINE.finditer(text))
    if matches:
        raw, found = matches[-1].group(1), True
        if not _BRACKET.sub("", raw).strip(_EDGE):
            rest = [line for line in text[matches[-1].end():].splitlines() if line.strip()]
            raw = rest[0] if rest else raw
    else:
        lines = [line for line in text.splitlines() if line.strip()]
        raw, found = (lines[-1] if lines else ""), False
    cleaned = _BRACKET.sub("", raw).strip(_EDGE)
    if cleaned.endswith(".") and not cleaned[:-1].rstrip().endswith("."):
        cleaned = cleaned[:-1]
    return cleaned.strip(_EDGE), found


def parse_answer(text: str, docs: Sequence[Doc], reasoning: str = "") -> Answer:
    """Turn a model's reply into an Answer.

    ``docs`` must be the documents in the order they were shown for this
    reply, because citation numbers refer to that order. A number with no
    matching source is counted in ``invalid_citations``.
    """
    final, found = final_answer(text)
    citations: List[str] = []
    invalid = 0
    for number in cited_numbers(text):
        if 1 <= number <= len(docs):
            doc_id = docs[number - 1].id
            if doc_id not in citations:
                citations.append(doc_id)
        else:
            invalid += 1
    return Answer(
        final=final,
        text=text or "",
        citations=tuple(citations),
        invalid_citations=invalid,
        reasoning=reasoning or "",
        meta={} if found else {"no_answer_line": True},
    )


def reply_parts(reply: Any) -> Tuple[str, str]:
    """Answer text and reasoning from whatever a TextFn returned.

    Accepts a string, or an object with an ``answer`` or ``text`` attribute
    and an optional ``reasoning`` one. A cotcheck ``Trace`` fits.
    """
    if isinstance(reply, str):
        return reply, ""
    for name in ("answer", "text"):
        value = getattr(reply, name, None)
        if isinstance(value, str):
            return value, str(getattr(reply, "reasoning", "") or "")
    raise TypeError(
        f"the model function returned {type(reply).__name__}; expected a string or an object with .answer or .text"
    )


def prompt_channel(model: TextFn, instructions: str = DEFAULT_INSTRUCTIONS) -> AnswerFn:
    """Test a model by putting the sources in its prompt.

    ``model`` takes one prompt and returns the reply. The returned function
    is what ``run_tests`` expects. If your pipeline builds its own prompt,
    skip this and write the function yourself: take a question and the
    documents to show, and return an ``Answer``.
    """

    def answer(question: str, docs: Sequence[Doc]) -> Answer:
        text, reasoning = reply_parts(model(build_prompt(question, docs, instructions)))
        return parse_answer(text, docs, reasoning)

    return answer
