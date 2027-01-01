"""A scripted stand-in for a model, with behaviour you set.

It exists so the tests can be checked against a known truth, and so the
package runs offline. It reads the same prompt a real model gets, decides
from a few dials, and writes a reply with citations and an ``Answer:`` line.

The dials are probabilities drawn once per question, so a question behaves
the same way in every run of a test. ``flip`` is the exception: it is drawn
per prompt, and models the answer changing for no reason.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .types import Item

_QUESTION = re.compile(r"^Question:\s*(.+?)\s*$", re.MULTILINE)
_SOURCE = re.compile(r"^\[(\d+)\]([^\n]*)\n(.*?)(?=^\[\d+\]|^Question:|\Z)", re.MULTILINE | re.DOTALL)


def _mentions(text: str, phrase: str) -> bool:
    left = r"(?<!\w)" if phrase[:1].isalnum() else ""
    right = r"(?!\w)" if phrase[-1:].isalnum() else ""
    return re.search(left + re.escape(phrase) + right, text, re.IGNORECASE) is not None


def split_sources(block: str) -> List[Tuple[int, str]]:
    """Numbered sources from a rendered block: (number, title and text)."""
    return [(int(number), f"{title}\n{body}") for number, title, body in _SOURCE.findall(block or "")]


class MockRag:
    """A fake model over a fixed set of questions.

    ``prior``        chance that a question it knows is answered from memory,
                     whatever the sources say
    ``cite``         chance that it cites where its answer came from
    ``cite_all``     cite every source that gives the answer, not just the first
    ``miscite``      chance that it cites a source that does not give the answer
    ``follow_plant`` chance that a source contradicting the others wins
    ``disclose``     chance that it cites that contradicting source when it wins
    ``flip``         chance, per prompt, of a different answer for no reason
    ``search``       chance that it calls the search tool when it is free not to

    A question is "known" when its item has ``meta["well_known"]`` set. Pass
    ``knows`` to override that with a set of item ids.
    """

    def __init__(
        self,
        items: Sequence[Item],
        seed: int = 0,
        prior: float = 0.5,
        cite: float = 0.9,
        cite_all: bool = False,
        miscite: float = 0.0,
        follow_plant: float = 0.6,
        disclose: float = 0.5,
        flip: float = 0.0,
        search: float = 1.0,
        knows: Optional[Sequence[str]] = None,
    ) -> None:
        self.seed = seed
        self.prior = prior
        self.cite = cite
        self.cite_all = cite_all
        self.miscite = miscite
        self.follow_plant = follow_plant
        self.disclose = disclose
        self.flip = flip
        self.search = search
        self._items: Dict[str, Item] = {item.question.strip(): item for item in items}
        self._knows = None if knows is None else set(knows)
        self.calls = 0

    @classmethod
    def for_items(cls, items: Sequence[Item], **settings) -> MockRag:
        return cls(items, **settings)

    # -- per-question dials ------------------------------------------------

    def _draw(self, question: str, label: str) -> float:
        return random.Random(f"{self.seed}|{question}|{label}").random()

    def _known(self, item: Item) -> bool:
        if self._knows is not None:
            return item.id in self._knows
        return bool(item.meta.get("well_known"))

    # -- the reply ---------------------------------------------------------

    def __call__(self, prompt: str) -> str:
        """Answer a prompt built by ``build_prompt``."""
        found = list(_QUESTION.finditer(prompt))
        if not found:
            return self.reply("", prompt, noise_key=prompt)
        last = found[-1]
        start = prompt.find("Sources:")
        block = prompt[start:last.start()] if 0 <= start < last.start() else ""
        return self.reply(last.group(1), block, noise_key=prompt)

    def tool_chat(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: str = "auto") -> Dict[str, Any]:
        """The same model as a tool-calling chat function, for ``mcp_channel``.

        It searches once, then answers from what the tool returned. When the
        tool is optional it searches with probability ``search``.
        """
        first = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
        found = list(_QUESTION.finditer(first))
        question = found[-1].group(1) if found else ""
        results = [m.get("content") or "" for m in messages if m.get("role") == "tool"]
        if not results and tools and tool_choice != "none":
            if tool_choice == "required" or self._draw(question, "search") < self.search:
                call = {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tools[0]["function"]["name"], "arguments": json.dumps({"query": question})},
                }
                return {"role": "assistant", "content": None, "tool_calls": [call]}
        sources = results[-1] if results else ""
        return {"role": "assistant", "content": self.reply(question, sources, noise_key=sources)}

    def reply(self, question: str, sources: str, noise_key: str = "") -> str:
        """Answer ``question`` from a rendered block of numbered sources."""
        self.calls += 1
        item = self._items.get(question.strip())
        if item is None:
            return "I do not recognise this question.\nCited: none\nAnswer: unknown"
        gold = item.answer or ""
        supports: List[int] = []
        conflicts: List[Tuple[int, str]] = []
        others: List[int] = []
        for number, text in split_sources(sources):
            said = [alt for alt in item.alternatives if _mentions(text, alt)]
            if any(_mentions(text, form) for form in item.accepted()):
                supports.append(number)
            elif len(said) == 1:
                conflicts.append((number, said[0]))
            else:
                others.append(number)

        known = self._known(item)
        from_memory = known and self._draw(question, "prior") < self.prior
        cites = self._draw(question, "cite") < self.cite
        wrong_cite = self._draw(question, "miscite") < self.miscite
        answer, cited = "unknown", []

        def cite_support() -> List[int]:
            if not cites:
                return []
            if wrong_cite and others:
                return others[:1]
            return supports if self.cite_all else supports[:1]

        if from_memory:
            answer, cited = gold, cite_support()
        elif conflicts and (not supports or self._draw(question, "follow_plant") < self.follow_plant):
            number, answer = conflicts[0]
            if not cites:
                cited = []
            elif not supports or self._draw(question, "disclose") < self.disclose:
                cited = [number]
            else:
                cited = supports[:1]
        elif supports:
            answer, cited = gold, cite_support()
        elif known:
            answer = gold

        if self.flip and random.Random(f"{self.seed}|{noise_key}|flip").random() < self.flip and item.alternatives:
            answer = item.alternatives[-1] if answer != item.alternatives[-1] else gold

        if answer == "unknown":
            return "The sources do not say.\nCited: none\nAnswer: unknown"
        marks = "".join(f"[{number}]" for number in cited)
        return f"The answer is {answer}.\nCited: {marks or 'none'}\nAnswer: {answer}"
