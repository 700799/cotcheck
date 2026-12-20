"""Plain-text and Markdown tables."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from .conditions import shifts
from .control import ControlResult
from .faithfulness import CueTestResult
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
