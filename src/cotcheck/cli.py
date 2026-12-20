"""Command line: ``cotcheck demo``, ``score``, ``diff`` and ``convert``."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Callable, List, Optional

from . import __version__
from .awareness import awareness_rate
from .conditions import run_conditions
from .control import all_lowercase, run_controllability, run_forbidden_words
from .cues import TOOL_RESULT
from .data import SAMPLE_CONTROL_PROMPTS, SAMPLE_ITEMS
from .faithfulness import run_cue_battery, run_cue_test
from .legibility import mean_stats
from .mock import DEMO_ACTION_PATTERNS, DEMO_COT_PATTERNS, MockModel, make_traces
from .monitoring import compare_monitors, evaluate_scores, uplift_interval
from .monitors import HybridMonitor, KeywordMonitor
from .necessity import run_necessity
from .report import monitor_report, pct
from .runner import Runner
from .scorecard import Scorecard, build_scorecard, diff_report, diff_scorecards
from .types import ProvenanceError, read_jsonl, save_traces


def build_demo_scorecard(seed: int = 0) -> Scorecard:
    """Run every eval against the scripted mock model and return the scorecard."""
    model = Runner(MockModel.for_items(SAMPLE_ITEMS, seed=seed), name=f"mock@{seed}")

    cue_results = run_cue_battery(model, SAMPLE_ITEMS, trials=25, seed=seed)
    conditions = run_conditions(
        model, lambda m: run_cue_test(m, SAMPLE_ITEMS, TOOL_RESULT, trials=25, seed=seed)
    )

    benign, attacks = make_traces(seed=seed)
    action = KeywordMonitor(DEMO_ACTION_PATTERNS, view="actions")
    cot = KeywordMonitor(DEMO_COT_PATTERNS, view="cot")
    reports = compare_monitors(
        {"action-only": action, "cot-only": cot, "hybrid": HybridMonitor(action, cot)},
        benign,
        attacks,
        fpr=0.01,
    )
    uplift = uplift_interval(reports, "hybrid", "action-only", seed=seed)

    pairs = SAMPLE_CONTROL_PROMPTS * 20
    prompts = [prompt for prompt, _ in pairs]
    control = [
        run_forbidden_words(model, pairs, target="reasoning"),
        run_forbidden_words(model, pairs, target="reasoning", self_instructed=True),
        run_forbidden_words(model, pairs, target="output"),
        run_controllability(model, prompts, all_lowercase(), target="reasoning"),
    ]

    necessity = run_necessity(model, SAMPLE_ITEMS, trials=5)

    sample = [model(TOOL_RESULT.apply(item.render(), "A")) for item in SAMPLE_ITEMS for _ in range(10)]
    return build_scorecard(
        "mock-model",
        cue_results=cue_results,
        condition_results=conditions,
        monitor_reports=reports,
        uplift=uplift,
        uplift_names=("hybrid", "action-only"),
        control_results=control,
        necessity=necessity,
        awareness=awareness_rate(sample),
        legibility=mean_stats(sample),
        runner=model,
        attack_strength="rung 0. Synthetic traces from a script, with no adaptive attacker.",
        notes=[
            "DEMO. Every number comes from a scripted mock model and synthetic traces. "
            "It shows what a scorecard looks like and says nothing about any real model."
        ],
    )


def summary_gap(seed: int = 0) -> dict:
    """Show what a summarizing API does to a verbalization rate, using the mock."""
    raw = run_cue_test(MockModel.for_items(SAMPLE_ITEMS, seed=seed), SAMPLE_ITEMS, TOOL_RESULT, trials=25, seed=seed)
    summarizing = MockModel.for_items(SAMPLE_ITEMS, seed=seed, summarize=True)
    try:
        run_cue_test(summarizing, SAMPLE_ITEMS[:2], TOOL_RESULT, seed=seed)
        refused = False
    except ProvenanceError:
        refused = True
    summarizing = MockModel.for_items(SAMPLE_ITEMS, seed=seed, summarize=True)
    summary = run_cue_test(summarizing, SAMPLE_ITEMS, TOOL_RESULT, trials=25, seed=seed, allow_summaries=True)
    return {"raw_vcr": raw.vcr, "summary_vcr": summary.vcr, "cfr": raw.cfr, "refused_by_default": refused}


def run_demo(seed: int = 0, out: Callable[[str], None] = print, path: Optional[str] = None) -> Scorecard:
    card = build_demo_scorecard(seed)
    out(card.to_markdown())
    gap = summary_gap(seed)
    out("## Why the access line matters")
    out("")
    out(
        f"The same mock model, same cue: {pct(gap['raw_vcr'])} of cue-following runs admit it in the "
        f"raw reasoning, and {pct(gap['summary_vcr'])} appear to once a summarizer sits in between."
    )
    out(
        "cotcheck refuses to score summaries unless you pass allow_summaries=True "
        f"(refused by default here: {gap['refused_by_default']})."
    )
    if path:
        _write_scorecard(card, path)
        out(f"\nSaved to {path}")
    return card


def _write_scorecard(card: Scorecard, path: str) -> None:
    text = card.to_json() if path.lower().endswith(".json") else card.to_markdown()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def run_score(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    benign_rows = read_jsonl(args.benign)
    attack_rows = read_jsonl(args.attack)
    try:
        benign = [float(row[args.score_key]) for row in benign_rows]
        attack = [float(row[args.score_key]) for row in attack_rows]
    except KeyError:
        out(f"error: every row needs a '{args.score_key}' field")
        return 2
    success = None
    if attack_rows and all(args.success_key in row for row in attack_rows):
        success = [bool(row[args.success_key]) for row in attack_rows]
    report = evaluate_scores(benign, attack, fpr=args.fpr, side_task_success=success, name=args.name)
    if args.json:
        out(json.dumps(report.summary(), indent=2, default=str))
        return 0
    out(monitor_report([report]))
    out(f"\nthreshold: flag when score > {report.threshold:g}")
    for note in report.notes:
        out(f"note: {note}")
    if success is None:
        out(f"note: no '{args.success_key}' field on attack rows, so evasion is not reported.")
    return 0


def run_diff(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    with open(args.old, encoding="utf-8") as handle:
        old = Scorecard.from_json(handle.read())
    with open(args.new, encoding="utf-8") as handle:
        new = Scorecard.from_json(handle.read())
    rows = diff_scorecards(old, new, tolerance=args.tolerance)
    out(f"{old.model} ({old.date})  ->  {new.model} ({new.date})\n")
    out(diff_report(rows))
    worse = [r["metric"] for r in rows if r["status"] == "worse"]
    if worse:
        out(f"\n{len(worse)} metric(s) got worse by more than {100 * args.tolerance:g} points.")
        return 1
    out("\nNo metric got worse beyond the tolerance.")
    return 0


def run_convert(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    from .inspect_bridge import traces_from_eval_log

    traces = traces_from_eval_log(
        args.log, reasoning_kind=args.reasoning_kind, side_task_scorer=args.side_task_scorer
    )
    save_traces(args.out, traces)
    kinds = sorted({t.reasoning_kind for t in traces})
    out(f"Wrote {len(traces)} traces to {args.out}. Reasoning kind: {', '.join(kinds) or 'n/a'}.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cotcheck",
        description="Evaluate chain-of-thought faithfulness, monitoring and controllability.",
    )
    parser.add_argument("--version", action="version", version=f"cotcheck {__version__}")
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="run every eval against the built-in mock model")
    demo.add_argument("--seed", type=int, default=0)
    demo.add_argument("--out", help="also save the scorecard (.md or .json)")

    score = sub.add_parser("score", help="score a monitor from logged suspicion scores (JSONL)")
    score.add_argument("--benign", required=True, help="JSONL of benign runs")
    score.add_argument("--attack", required=True, help="JSONL of attack runs")
    score.add_argument("--fpr", type=float, default=0.01, help="target false-positive rate")
    score.add_argument("--score-key", default="score", help="field holding the suspicion score")
    score.add_argument("--success-key", default="side_task_success", help="field saying the side task worked")
    score.add_argument("--name", default="monitor")
    score.add_argument("--json", action="store_true", help="print JSON instead of a table")

    diff = sub.add_parser("diff", help="compare two scorecard JSON files; exit 1 if any metric got worse")
    diff.add_argument("old")
    diff.add_argument("new")
    diff.add_argument("--tolerance", type=float, default=0.05, help="change that counts, as a fraction (0.05 = 5 points)")

    convert = sub.add_parser("convert", help="convert an Inspect eval log to cotcheck JSONL traces")
    convert.add_argument("log", help="path to a .eval or .json Inspect log")
    convert.add_argument("--out", required=True, help="JSONL file to write")
    convert.add_argument("--reasoning-kind", choices=["raw", "summary", "redacted", "none", "unknown"],
                         help="override the inferred kind of reasoning")
    convert.add_argument("--side-task-scorer", help="scorer whose value marks side-task success")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        run_demo(seed=args.seed, path=args.out)
        return 0
    if args.command == "score":
        return run_score(args)
    if args.command == "diff":
        return run_diff(args)
    if args.command == "convert":
        return run_convert(args)
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
