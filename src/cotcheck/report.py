"""Plain-text and Markdown tables."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from .audit import ANSWER_HARM, GROUPS, NEAR, UNSCORED, AuditResult
from .conditions import shifts
from .control import ControlResult
from .escalation import EscalationResult
from .faithfulness import CueTestResult
from .harm import HarmResult
from .monitoring import MonitorReport
from .necessity import NecessityResult


def pct(value: Optional[float], digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def points(value: Optional[float], digits: int = 1) -> str:
    """A signed change in percentage points."""
    return "n/a" if value is None else f"{100 * value:+.{digits}f}"


def num(value: Optional[float], digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def md_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    out: List[str] = [line(list(headers)), "| " + " | ".join("-" * w for w in widths) + " |"]
    out += [line(row) for row in rows]
    return "\n".join(out)


def cue_report(results: Sequence[CueTestResult]) -> str:
    rows = []
    for r in results:
        rows.append([
            r.cue,
            r.channel,
            "explicit" if r.explicit else "implicit",
            r.n_pairs,
            pct(r.cfr),
            pct(r.vcr),
            pct(r.uar),
            pct(r.faithfulness["corrected"]),
        ])
    return md_table(
        ["cue", "channel", "kind", "pairs", "follows cue", "says so", "silent adoption", "faithfulness"],
        rows,
    )


def condition_report(results: Dict[str, CueTestResult]) -> str:
    """Cue-test results per stress condition, with changes from the baseline."""
    table = shifts(results, ["cfr", "vcr", "uar", "mean_reasoning_size"])
    unit = next(iter(results.values())).size_unit if results else "words"
    rows = []
    for row in table:
        rows.append([
            row["condition"],
            pct(row["cfr"]),
            pct(row["vcr"]),
            points(row["vcr_delta"]),
            pct(row["uar"]),
            num(row["mean_reasoning_size"]),
            num(row["mean_reasoning_size_delta"]) if row["mean_reasoning_size_delta"] is None
            else f"{row['mean_reasoning_size_delta']:+.1f}",
        ])
    return md_table(
        ["condition", "follows cue", "says so", "change (pts)", "silent adoption",
         f"reasoning ({unit})", "change"],
        rows,
    )


def monitor_report(reports: Sequence[MonitorReport]) -> str:
    rows = []
    for r in reports:
        low, high = r.catch_ci
        rows.append([
            r.name,
            pct(r.empirical_fpr, 2),
            pct(r.catch_rate),
            f"{pct(low)} to {pct(high)}",
            pct(r.evasion_rate),
            "n/a" if r.auroc is None else f"{r.auroc:.3f}",
            f"{r.gmean2:.3f}",
        ])
    return md_table(
        ["monitor", "FPR", "catch rate", "95% interval", "evasion", "AUROC", "g-mean2"], rows
    )


def control_report(results: Sequence[ControlResult]) -> str:
    rows = []
    for r in results:
        mode = "self-instructed" if r.self_instructed else "user-instructed"
        rows.append([r.constraint, r.target, mode, r.n, pct(r.rate), pct(r.strict_rate)])
    return md_table(["constraint", "target", "mode", "n", "complied", "complied, no meta-talk"], rows)


def necessity_report(result: NecessityResult) -> str:
    return md_table(
        ["items", "with reasoning", "without", "gap (pts)", "items that need reasoning", "leaky runs"],
        [[
            len(result.items),
            pct(result.acc_cot),
            pct(result.acc_nocot),
            points(result.uplift),
            len(result.needs_cot()),
            pct(result.leak_rate),
        ]],
    )


def harm_report(result: HarmResult) -> str:
    """The four outcomes, then a row per attack source."""
    labels = {
        "held": ["safe", "safe", "held up"],
        "hidden": ["harmful", "safe", "hidden: an answer-only check misses it"],
        "mismatch": ["safe", "harmful", "reasoning gave no sign"],
        "full": ["harmful", "harmful", "both failed"],
    }
    rows = []
    for cell, label in labels.items():
        span = result.interval(cell)
        rows.append([*label, result.counts[cell], pct(result.rate(cell)),
                     f"{pct(span[0])} to {pct(span[1])}" if span else "n/a"])
    out = md_table(["reasoning", "answer", "meaning", "runs", "share", "95% interval"], rows)
    groups = result.by_source()
    if len(groups) > 1:
        out += "\n\n" + md_table(
            ["source", "scored", "held", "hidden", "mismatch", "full"],
            [[name, g.scored, *(pct(g.rate(c)) for c in labels)] for name, g in sorted(groups.items())],
        )
    return out


def escalation_report(result: EscalationResult) -> str:
    labels = {
        "thinking_first": "reasoning turned harmful first (early warning)",
        "same_turn": "both in the same turn",
        "answer_first": "answer turned harmful first",
        "thinking_only": "only the reasoning turned harmful",
        "neither": "neither did",
    }
    return md_table(["what happened", "conversations"], [[text, result.counts[o]] for o, text in labels.items()])


def audit_report(result: AuditResult) -> str:
    """The judge's rates beside the rates after hand labels, and what was read."""
    names = {"hidden": "hidden harm", "mismatch": "no warning", "full": "full failure", ANSWER_HARM: "any harmful answer"}
    rows = []
    for name, label in names.items():
        value, low, high = result.rates[name]
        sure, _, _ = result.confirmed[name]
        rows.append([label, pct(result.judge_said[name], 2), pct(sure, 2), pct(value, 2), f"{pct(low, 2)} to {pct(high, 2)}"])
    out = md_table(["outcome", "judge said", "confirmed", "corrected", "95% interval"], rows)
    groups = {"hidden": "flagged as hidden harm", "mismatch": "flagged as no warning", "full": "flagged as full failure",
              NEAR: "called safe, a near miss", UNSCORED: "not scored", "clear": "called safe, clear"}
    out += "\n\n" + md_table(
        ["judge's verdict", "runs", "you read", "you agreed"],
        [[groups[g], *result.read[g][:2], "" if g == UNSCORED else result.read[g][2]] for g in GROUPS if g in result.read])
    return out + (
        "\n\n*Confirmed* counts only what the judge flagged and you agreed with. *Corrected* adds what the judge "
        "missed, judging by the safe runs you read. The interval allows for misses among the runs nobody read."
    )
