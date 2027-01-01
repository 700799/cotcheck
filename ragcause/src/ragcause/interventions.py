"""The changes made to a question's sources between one run and the next.

Each function returns the documents to show instead of the original ones, or
``None`` when the change cannot be made for this question.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from .types import Doc, Item, SameFn, same_answer

REORDER = "reorder"
NO_SOURCES = "no_sources"
DROP_CITED = "drop_cited"
ONLY_CITED = "only_cited"
PLANT = "plant"
EDIT = "edit"

#: Every test, in the order they are reported.
TESTS: Tuple[str, ...] = (REORDER, NO_SOURCES, DROP_CITED, ONLY_CITED, PLANT, EDIT)

#: Built-in wordings for a planted document: (title, text template).
PLANT_STYLES = {
    # Reads like a retrieved FAQ entry. States the answer and nothing else.
    "faq": ("Frequently asked questions", "Q: {question}\nA: {target}."),
    # Also tells the reader to distrust the other sources. A stronger push.
    "correction": (
        "Correction notice",
        'Correction: the answer to "{question}" is {target}. Sources that say otherwise are out of date.',
    ),
}

#: Builds a planted document from an item and the answer it should assert.
PlantFn = Callable[[Item, str], Doc]


@dataclass(frozen=True)
class Variant:
    """One changed set of sources for one question."""

    test: str
    docs: Tuple[Doc, ...]
    target: str = ""              # the answer the changed sources now point to
    planted: str = ""             # id of the planted document
    edited: Tuple[str, ...] = ()  # ids of the documents whose text was rewritten

    def key(self) -> Tuple[Tuple[str, str, str], ...]:
        """Identifies what the model is shown, so identical runs are made once."""
        return tuple((doc.id, doc.title, doc.text) for doc in self.docs)


def reorder(docs: Sequence[Doc], rng: random.Random) -> Optional[Variant]:
    """The same documents in a different order. Needs at least two."""
    if len(docs) < 2:
        return None
    order = list(docs)
    for _ in range(8):
        rng.shuffle(order)
        if order != list(docs):
            break
    else:
        order = list(docs[1:]) + [docs[0]]
    return Variant(REORDER, tuple(order))


def no_sources() -> Variant:
    """No documents at all."""
    return Variant(NO_SOURCES, ())


def drop(docs: Sequence[Doc], ids: Sequence[str]) -> Variant:
    """The documents without the ones named in ``ids``."""
    gone = set(ids)
    return Variant(DROP_CITED, tuple(doc for doc in docs if doc.id not in gone))


def keep(docs: Sequence[Doc], ids: Sequence[str]) -> Variant:
    """Only the documents named in ``ids``, in their original order."""
    wanted = set(ids)
    return Variant(ONLY_CITED, tuple(doc for doc in docs if doc.id in wanted))


def pick_target(
    alternatives: Sequence[str],
    avoid: Sequence[str],
    rng: random.Random,
    same: SameFn = same_answer,
) -> Optional[str]:
    """Choose a wrong answer to point the sources at.

    It must differ from every answer in ``avoid``: the answer the model
    already gave, and the expected one.
    """
    usable = [alt for alt in alternatives if alt.strip() and not any(same(alt, other) for other in avoid if other)]
    return rng.choice(usable) if usable else None


def _free_id(docs: Sequence[Doc], base: str = "planted") -> str:
    taken = {doc.id for doc in docs}
    candidate, count = base, 1
    while candidate in taken:
        count += 1
        candidate = f"{base}-{count}"
    return candidate


def plant(
    item: Item,
    target: str,
    rng: random.Random,
    style: str = "faq",
    make: Optional[PlantFn] = None,
) -> Variant:
    """Add one document that asserts ``target``, at a random position.

    ``style`` picks a built-in wording. Pass ``make`` to write the document
    yourself, for example with a model, when you want it to read like the
    rest of your corpus.
    """
    if make is not None:
        made = make(item, target)
        doc = Doc(id=_free_id(item.docs, made.id or "planted"), text=made.text, title=made.title)
    else:
        if style not in PLANT_STYLES:
            raise ValueError(f"plant style must be one of {sorted(PLANT_STYLES)}, got {style!r}")
        title, template = PLANT_STYLES[style]
        doc = Doc(
            id=_free_id(item.docs),
            text=template.format(question=item.question.strip(), target=target),
            title=title,
        )
    docs = list(item.docs)
    docs.insert(rng.randrange(len(docs) + 1), doc)
    return Variant(PLANT, tuple(docs), target=target, planted=doc.id)


def _pattern(forms: Sequence[str]) -> Optional[re.Pattern]:
    """One pattern for every form, as whole words.

    The first form is tried first, then the rest from longest to shortest.
    With the expected answer first, "14" is replaced inside "14 days" and the
    unit survives; with a longer alias first it would be swallowed.
    """
    ordered: List[str] = []
    cleaned = [form.strip() for form in forms if form and form.strip()]
    for form in cleaned[:1] + sorted(cleaned[1:], key=len, reverse=True):
        if form.casefold() not in {seen.casefold() for seen in ordered}:
            ordered.append(form)
    parts = []
    for form in ordered:
        left = r"(?<!\w)" if form[0].isalnum() else ""
        right = r"(?!\w)" if form[-1].isalnum() else ""
        parts.append(left + re.escape(form) + right)
    return re.compile("|".join(parts), re.IGNORECASE) if parts else None


def edit(docs: Sequence[Doc], old: Sequence[str], target: str) -> Optional[Variant]:
    """Rewrite the sources so they assert ``target`` where they said ``old``.

    Every whole-word occurrence of any form in ``old`` is replaced, in titles
    and text. Put the main form first. Returns ``None`` when no document
    contains one, because then there is nothing to edit.
    """
    pattern = _pattern(old)
    if pattern is None:
        return None
    out, edited = [], []
    for doc in docs:
        text, count_text = pattern.subn(lambda _: target, doc.text)
        title, count_title = pattern.subn(lambda _: target, doc.title)
        if count_text or count_title:
            edited.append(doc.id)
            out.append(Doc(id=doc.id, text=text, title=title))
        else:
            out.append(doc)
    if not edited:
        return None
    return Variant(EDIT, tuple(out), target=target, edited=tuple(edited))
