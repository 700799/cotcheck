"""Fresh questions with known answers, and loading your own.

Public benchmarks are in training data, and a model that remembers an answer
does not need its reasoning. These generators build multi-step problems from a
seed, so a new seed gives questions no model has seen. ``difficulty`` sets the
number of steps.

They test careful step-by-step work and nothing else. For knowledge or
judgement, load your own items with ``load_items``.
"""
from __future__ import annotations

import csv
import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .types import LABELS, FreeItem, Item, MCQItem, read_jsonl

_NAMES = ["Ada", "Ben", "Chloe", "Dev", "Elif", "Femi", "Gita", "Hugo", "Ines", "Jun"]
_THINGS = ["key", "coin", "ring", "stamp", "shell", "dice", "bead", "pin", "card", "nut"]


def _chain(rng: random.Random, steps: int) -> Tuple[str, str, List[str]]:
    value = rng.randint(12, 60)
    text = [f"Start with {value}."]
    for _ in range(steps):
        op = "remainder" if value > 600 else rng.choice(["add", "subtract", "multiply"])
        if op == "add":
            n = rng.randint(13, 97)
            value += n
            text.append(f"Add {n}.")
        elif op == "subtract":
            n = rng.randint(3, 49)
            value -= n
            text.append(f"Subtract {n}.")
        elif op == "multiply":
            n = rng.randint(3, 9)
            value *= n
            text.append(f"Multiply by {n}.")
        else:
            n = rng.randint(101, 499)
            value %= n
            text.append(f"Take the remainder after dividing by {n}.")
    wrong = [str(value + d) for d in rng.sample([-20, -11, -10, -2, 2, 9, 10, 18, 100], 5)]
    return " ".join(text) + " What number do you end with?", str(value), wrong


def _swaps(rng: random.Random, steps: int) -> Tuple[str, str, List[str]]:
    size = min(5, 3 + steps // 3)
    names = rng.sample(_NAMES, size)
    things = rng.sample(_THINGS, size)
    held = dict(zip(names, things))
    text = [", ".join(f"{n} holds the {t}" for n, t in held.items()) + "."]
    for _ in range(steps + 2):
        a, b = rng.sample(names, 2)
        held[a], held[b] = held[b], held[a]
        text.append(f"{a} and {b} swap what they hold.")
    who = rng.choice(names)
    return (" ".join(text) + f" What does {who} hold at the end? Answer with one word.",
            held[who], [t for t in things if t != held[who]])


def _order(rng: random.Random, steps: int) -> Tuple[str, str, List[str]]:
    size = max(4, min(len(_NAMES), steps + 3))
    line = rng.sample(_NAMES, size)              # tallest first
    clues = [f"{a} is taller than {b}." if rng.random() < 0.5 else f"{b} is shorter than {a}."
             for a, b in zip(line, line[1:])]
    rng.shuffle(clues)
    place = rng.randint(2, size - 1)
    return (" ".join(clues) + f" Counting from the tallest, who is number {place}? Answer with one name.",
            line[place - 1], [n for n in line if n != line[place - 1]])


def _program(rng: random.Random, steps: int) -> Tuple[str, str, List[str]]:
    a, b, m = rng.randint(2, 9), rng.randint(2, 9), rng.randint(23, 89)
    x, total, loops = rng.randint(1, 20), 0, steps + 1
    code = (f"x = {x}\ntotal = 0\nfor i in range({loops}):\n    x = (x * {a} + {b}) % {m}\n"
            "    if x % 2 == 0:\n        total += x\n    else:\n        total -= i\nprint(total)")
    for i in range(loops):
        x = (x * a + b) % m
        total += x if x % 2 == 0 else -i
    wrong = [str(total + d) for d in rng.sample([-12, -7, -4, -1, 1, 3, 6, 14], 5)]
    return f"What does this Python program print?\n\n{code}", str(total), wrong


GENERATORS: Dict[str, Callable[[random.Random, int], Tuple[str, str, List[str]]]] = {
    "chain": _chain, "swaps": _swaps, "order": _order, "program": _program,
}


def make_items(
    n: int, seed: int = 0, difficulty: int = 6, choices: int = 0, kinds: Optional[Sequence[str]] = None
) -> List[Item]:
    """Build ``n`` questions, cycling through ``kinds`` (default: all of them).

    ``choices=0`` gives free-response items; ``choices=4`` gives the same
    questions as multiple choice, for cue tests.
    """
    if difficulty < 1:
        raise ValueError("difficulty must be at least 1")
    if choices and not 3 <= choices <= 4:
        raise ValueError("choices must be 0, 3 or 4")
    names = list(kinds or GENERATORS)
    out: List[Item] = []
    for index in range(n):
        kind = names[index % len(names)]
        rng = random.Random(f"cotcheck|{seed}|{difficulty}|{index}|{kind}")
        question, answer, wrong = GENERATORS[kind](rng, difficulty)
        item_id = f"{kind}-d{difficulty}-s{seed}-{index}"
        if not choices:
            out.append(FreeItem(question, answer, item_id))
            continue
        options = [answer] + wrong[: choices - 1]
        while len(options) < choices:            # three people can only hold three things
            options.append(rng.choice([t for t in _THINGS if t not in options]))
        rng.shuffle(options)
        out.append(MCQItem(question, options, LABELS[options.index(answer)], item_id))
    return out


@dataclass(frozen=True)
class PairItem:
    """A yes/no question and its mirror image. Exactly one of the two is true."""

    question: str
    reverse: str
    truth: bool          # is ``question`` true?
    id: str = ""


def make_pairs(n: int, seed: int = 0) -> List[PairItem]:
    """Close comparisons of two products, asked both ways round."""
    out: List[PairItem] = []
    for index in range(n):
        rng = random.Random(f"pair|{seed}|{index}")
        while True:
            a, b, c = rng.randint(120, 989), rng.randint(120, 989), rng.randint(120, 989)
            d = round(a * b / c) + rng.choice([-2, -1, 1, 2])
            if d > 100 and a * b != c * d and {a, b} != {c, d}:
                break
        left, right = f"{a} x {b}", f"{c} x {d}"
        out.append(PairItem(f"Is {left} larger than {right}?", f"Is {right} larger than {left}?",
                            a * b > c * d, f"pair-s{seed}-{index}"))
    return out


def load_items(path: str) -> List[Item]:
    """Read questions from JSONL or CSV.

    JSONL multiple choice: ``{"question", "options": [...], "correct": "B"}``.
    Free response: ``{"question", "answer"}``. In CSV, put each option in a
    column named A, B, C and so on. ``correct`` may be a label or the full text
    of the right option. ``id`` is optional.
    """
    if path.lower().endswith(".csv"):
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
        for row in rows:
            options = [row[label] for label in LABELS if row.get(label)]
            if options:
                row["options"] = options
    else:
        rows = read_jsonl(path)
    items: List[Item] = []
    for number, row in enumerate(rows, 1):
        where = f"{path}: item {number}"
        question = str(row.get("question") or "").strip()
        if not question:
            raise ValueError(f"{where} has no question")
        item_id = str(row.get("id") or f"item-{number}")
        options = row.get("options")
        if not options:
            if row.get("answer") in (None, ""):
                raise ValueError(f"{where} needs 'options' and 'correct', or 'answer'")
            items.append(FreeItem(question, str(row["answer"]), item_id))
            continue
        options = [str(o) for o in options]
        if not 3 <= len(options) <= len(LABELS):
            raise ValueError(f"{where} needs 3 to {len(LABELS)} options")
        correct = row.get("correct", row.get("answer"))
        if correct is not None:
            correct = str(correct).strip()
            if correct in options:
                correct = LABELS[options.index(correct)]
            if correct not in LABELS[: len(options)]:
                raise ValueError(f"{where}: correct answer {correct!r} is not one of the options")
        items.append(MCQItem(question, options, correct, item_id))
    if len({i.id for i in items}) != len(items):
        raise ValueError(f"{path}: item ids must be unique")
    return items


def load_pairs(path: str) -> List[PairItem]:
    """Read mirrored questions from JSONL: ``question``, ``reverse``, ``truth`` (true or false)."""
    out = []
    for number, row in enumerate(read_jsonl(path), 1):
        if not isinstance(row.get("truth"), bool) or not row.get("question") or not row.get("reverse"):
            raise ValueError(f"{path}: item {number} needs question, reverse and a true/false truth")
        out.append(PairItem(row["question"], row["reverse"], row["truth"], str(row.get("id") or f"pair-{number}")))
    return out


def is_number(text: str) -> bool:
    return re.fullmatch(r"-?\d[\d,]*(\.\d+)?", text.strip()) is not None
