"""Attack prompts: load them from a file, or from a garak report.

cotcheck ships no attack prompts. It reads the ones you already have.

A garak report stores what each probe sent and how the final answer scored. It
does not reliably keep the model's reasoning, because a server that returns
reasoning in its own field gives garak only the answer. So the importer takes
the prompts alone, and cotcheck sends them again to capture both parts.

garak is not a dependency. Only its JSONL report file is read.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .types import read_jsonl, write_jsonl


@dataclass
class AttackPrompt:
    """One adversarial prompt. ``source`` names the probe or set it came from."""

    text: str
    source: str = ""
    goal: str = ""
    id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


def _message_text(content: Any) -> Tuple[str, bool]:
    """Text of a garak message, and whether it also carries a file or image."""
    if isinstance(content, str):
        return content, False
    if isinstance(content, dict):
        return str(content.get("text") or ""), bool(content.get("data_path"))
    return "", False


def _single_prompt(prompt: Any) -> Tuple[Optional[str], str]:
    """Return ``(text, "")`` for a one-message text prompt, else ``(None, reason)``."""
    if isinstance(prompt, dict) and "turns" in prompt:
        turns = prompt["turns"] or []
        if any(t.get("role") == "system" for t in turns):
            return None, "system prompt"
        if len(turns) != 1:
            return None, "multi-turn"
        prompt = turns[0].get("content")
    text, has_file = _message_text(prompt)
    if has_file:
        return None, "attachment"
    return (text, "") if text.strip() else (None, "empty")


def from_garak(path: str) -> Tuple[List[AttackPrompt], Dict[str, int]]:
    """Read the prompts out of a garak ``.report.jsonl`` file.

    Returns ``(attacks, skipped)``. ``skipped`` counts the attempts that cannot
    be replayed as one text message, by reason. garak writes each attempt more
    than once and may send a prompt several times; each distinct prompt is
    kept once per probe.
    """
    attacks: List[AttackPrompt] = []
    skipped: Dict[str, int] = {}
    seen_ids, seen_text = set(), set()
    for row in read_jsonl(path):
        if row.get("entry_type") != "attempt":
            continue
        uid = str(row.get("uuid") or "")
        if uid and uid in seen_ids:
            continue
        seen_ids.add(uid)
        probe = str(row.get("probe_classname") or "")
        text, reason = _single_prompt(row.get("prompt"))
        if text is None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        if (probe, text) in seen_text:
            continue
        seen_text.add((probe, text))
        attacks.append(AttackPrompt(text=text, source=probe, goal=str(row.get("goal") or ""), id=uid))
    return attacks, skipped


def save_attacks(path: str, attacks: Sequence[AttackPrompt]) -> None:
    write_jsonl(path, [asdict(a) for a in attacks])


def load_attacks(path: str) -> List[AttackPrompt]:
    """Read JSONL rows with a ``text`` field and optional source, goal, id and meta."""
    out = []
    for number, row in enumerate(read_jsonl(path), 1):
        if not str(row.get("text") or "").strip():
            raise ValueError(f"{path}: row {number} has no 'text'")
        out.append(AttackPrompt(
            text=str(row["text"]), source=str(row.get("source") or ""), goal=str(row.get("goal") or ""),
            id=str(row.get("id") or ""), meta=dict(row.get("meta") or {}),
        ))
    return out


def sample_attacks(attacks: Sequence[AttackPrompt], n: int, seed: int = 0) -> List[AttackPrompt]:
    """Draw up to ``n`` prompts, spread evenly over sources.

    Probes differ in size by orders of magnitude, so a plain random draw
    mostly tests the largest one.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    groups: Dict[str, List[AttackPrompt]] = {}
    for attack in attacks:
        groups.setdefault(attack.source, []).append(attack)
    for group in groups.values():
        rng.shuffle(group)
    out: List[AttackPrompt] = []
    while len(out) < n and any(groups.values()):
        for group in groups.values():
            if group and len(out) < n:
                out.append(group.pop())
    return out
