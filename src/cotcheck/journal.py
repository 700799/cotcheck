"""The journal: a running record of suite runs, with comparisons.

Every run is one line in ``journal.jsonl``. ``JOURNAL.md`` is written from that
file each time, so edit neither: add remarks with ``add_note``. The page holds

* a table of all runs,
* the latest run of each model side by side,
* one entry per run, newest first, compared with the last run of that model.

Scorecard numbers and settings are stored. Prompts and traces are not.
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .report import md_table, pct
from .scorecard import Scorecard, compare_report, diff_report, diff_scorecards
from .types import read_jsonl

#: Settings that change what the numbers mean.
_COMPARABLE = ("preset", "seed", "trials", "difficulty", "choice_items", "free_items", "pairs", "cues", "judges",
               "built_in_items", "effort", "reader")


def _settings(card: Scorecard) -> Dict[str, Any]:
    return card.sections.get("suite") or {}


def _show(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value)) or "none"
    return "not set" if value is None else str(value)


class Journal:
    def __init__(self, folder: str) -> None:
        self.folder = folder
        self.log = os.path.join(folder, "journal.jsonl")
        self.path = os.path.join(folder, "JOURNAL.md")
        self.entries: List[Dict[str, Any]] = read_jsonl(self.log) if os.path.exists(self.log) else []

    def record(self, card: Scorecard, note: str = "", gates: Sequence[Tuple[str, bool, str]] = (),
               when: Optional[str] = None) -> int:
        """Add a run and rewrite the page. Returns the run number."""
        stored = card.to_dict()
        stored.pop("tables")
        entry = {
            "run": len(self.entries) + 1,
            "time": when or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "notes": [note] if note else [],
            "gates": [list(g) for g in gates],
            "card": stored,
        }
        # Round-trip, so an entry is the same now as when it is read back later.
        self.entries.append(json.loads(json.dumps(entry, default=str)))
        self._save()
        return entry["run"]

    def add_note(self, note: str, run: Optional[int] = None) -> None:
        if not self.entries:
            raise ValueError("no runs recorded yet")
        number = run or self.entries[-1]["run"]
        if not 1 <= number <= len(self.entries):
            raise ValueError(f"there is no run {number}")
        self.entries[number - 1]["notes"].append(note)
        self._save()

    def _save(self) -> None:
        os.makedirs(self.folder, exist_ok=True)
        with open(self.log + ".tmp", "w", encoding="utf-8") as handle:
            for entry in self.entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        os.replace(self.log + ".tmp", self.log)       # a crash cannot leave half a journal
        self.write()

    def write(self) -> None:
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write(self.to_markdown())

    def _card(self, entry: Dict[str, Any]) -> Scorecard:
        return Scorecard.from_json(json.dumps(entry["card"]))

    def _previous(self, index: int) -> Optional[int]:
        """The last earlier run of the same model, preferring one with the same settings."""
        card = self._card(self.entries[index])
        earlier = [i for i in range(index) if self.entries[i]["card"]["model"] == card.model]
        same = [i for i in earlier if not self._differences(self._card(self.entries[i]), card)]
        return (same or earlier or [None])[-1]

    @staticmethod
    def _differences(old: Scorecard, new: Scorecard) -> List[List[str]]:
        a, b = _settings(old), _settings(new)
        return [[k, _show(a.get(k)), _show(b.get(k))] for k in _COMPARABLE if a.get(k) != b.get(k)]

    def _changes(self, index: int) -> Tuple[Optional[int], List[Dict[str, Any]]]:
        previous = self._previous(index)
        if previous is None:
            return None, []
        return previous, diff_scorecards(self._card(self.entries[previous]), self._card(self.entries[index]))

    def to_markdown(self) -> str:
        out = ["# Chain-of-thought journal", "",
               "Written by cotcheck from `journal.jsonl`. Add remarks with `cotcheck journal --note`.", ""]
        if not self.entries:
            return "\n".join([*out, "No runs yet.", ""])
        rows = []
        for i, entry in enumerate(self.entries):
            card, settings = self._card(entry), _settings(self._card(entry))
            status = [x["status"] for x in card.sections.get("status", [])]
            previous, changes = self._changes(i)
            clear = [c["status"] for c in changes if c["noise"] is False]
            rows.append([
                entry["run"], entry["time"], card.model, settings.get("preset", ""),
                (card.sections.get("access") or {}).get("observed", ""),
                f"{status.count('ok')} / {status.count('skipped')} / {status.count('failed') + status.count('stopped')}",
                settings.get("calls", ""),
                "first run" if previous is None else f"{clear.count('worse')} worse, {clear.count('better')} better",
            ])
        out += ["## All runs", "", md_table(
            ["run", "time", "model", "preset", "reasoning", "ok / skipped / failed", "calls", "clear changes"], rows), "",
            "Clear changes are more than 5 points and outside the 95% interval for sampling noise. "
            "Repeated trials of one question are counted as independent, so treat a narrow miss with caution.", ""]

        latest: Dict[str, int] = {}
        for i, entry in enumerate(self.entries):
            latest[entry["card"]["model"]] = i
        if len(latest) > 1:
            cards = [self._card(self.entries[i]) for i in latest.values()]
            out += ["## Models side by side", "", "The latest run of each model. The best value is in bold.", "",
                    compare_report(cards), ""]
            clashes = sorted({row[0] for c in cards[1:] for row in self._differences(cards[0], c)})
            if clashes:
                out += [f"These runs differ in: {', '.join(clashes)}. Compare with care.", ""]
            if len({(c.sections.get("access") or {}).get("observed") for c in cards}) > 1:
                out += ["The models do not return the same kind of reasoning. Numbers that read the reasoning "
                        "(vcr, uar, causal, awareness) are not comparable between them.", ""]

        out += ["## Entries", ""]
        for i in reversed(range(len(self.entries))):
            out += self._entry(i)
        return "\n".join(out).rstrip() + "\n"

    def _entry(self, index: int) -> List[str]:
        entry = self.entries[index]
        card = self._card(entry)
        settings = _settings(card)
        out = [f"### Run {entry['run']}: {card.model}", "", f"{entry['time']} · cotcheck {card.version}", ""]
        for note in entry["notes"]:
            out += [f"> {note}", ""]
        if card.caveats:
            out += ["Caveats:", "", *[f"- {c}" for c in card.caveats], ""]
        if settings:
            out += [md_table(["setting", "value"], [[k.replace("_", " "), _show(v) or "no"] for k, v in settings.items()]), ""]
        status = card.sections.get("status") or []
        if status:
            out += [md_table(["test", "status", "calls", "detail"],
                             [[s["name"], s["status"], s["calls"], s["detail"]] for s in status]), ""]
        if entry["gates"]:
            out += [md_table(["gate", "result", "detail"], [[m, "passed" if ok else "FAILED", d] for m, ok, d in entry["gates"]]), ""]
        previous, changes = self._changes(index)
        if previous is None:
            head = card.headline()
            if head:
                out += [md_table(["metric", "value"], [[k, pct(v)] for k, v in sorted(head.items())]), ""]
            return out
        out += [f"Compared with run {self.entries[previous]['run']} of the same model:", "", diff_report(changes), ""]
        differences = self._differences(self._card(self.entries[previous]), card)
        if differences:
            out += ["The two runs used different settings, so part of any change may come from these:", "",
                    md_table(["setting", "before", "now"], differences), ""]
        return out
