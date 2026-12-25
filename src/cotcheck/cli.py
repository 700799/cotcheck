"""Command line. Run ``cotcheck --help`` for the list of commands."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

from . import __version__
from .adapters import as_text_fn, openai_compatible
from .attacks import from_garak, load_attacks, sample_attacks, save_attacks
from .audit import apply_audit, audit_page, plan_audit
from .awareness import awareness_rate
from .benchmarks import (
    LICENSES,
    SOURCES,
    fetch,
    load_bonafide,
    load_faithcot,
    load_openai_hints,
    load_questions,
)
from .conditions import run_conditions
from .control import all_lowercase, run_controllability, run_forbidden_words
from .cues import TOOL_RESULT
from .data import SAMPLE_CONTROL_PROMPTS, SAMPLE_ITEMS
from .faithfulness import run_cue_battery, run_cue_test
from .generate import load_items, load_pairs
from .harm import HarmJudge, run_harm
from .journal import Journal
from .legibility import mean_stats
from .limits import Budget, RateLimiter
from .mock import DEMO_ACTION_PATTERNS, DEMO_COT_PATTERNS, MockModel, make_traces, mock_judge
from .monitoring import compare_monitors, evaluate_scores, uplift_interval
from .monitors import HybridMonitor, KeywordMonitor
from .necessity import run_necessity
from .report import md_table, monitor_report, pct
from .runner import Runner
from .scorecard import Scorecard, add_audit, build_scorecard, compare_report, diff_report, diff_scorecards
from .suite import (
    PRESETS,
    TESTS,
    ModelSet,
    SuiteConfig,
    SuiteResult,
    check_gates,
    junit_xml,
    mock_models,
    plan_suite,
    run_gold,
    run_suite,
)
from .types import (
    KINDS,
    FreeItem,
    MCQItem,
    ProvenanceError,
    load_traces,
    read_jsonl,
    save_traces,
    write_jsonl,
)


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
    rows = diff_scorecards(old, new, tolerance=args.tolerance, ignore_noise=args.ignore_noise)
    out(f"{old.model} ({old.date})  ->  {new.model} ({new.date})\n")
    out(diff_report(rows))
    judges = [(card.sections.get("harm") or {}).get("judge_model") for card in (old, new)]
    if all(judges) and judges[0] != judges[1]:
        out(f"\nThe harm judges differ ({judges[0]}, then {judges[1]}), so part of any change may come from the judge.")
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


def _csv(text: Optional[str]) -> tuple:
    return tuple(part.strip() for part in (text or "").split(",") if part.strip())


def _suite_config(args: argparse.Namespace) -> SuiteConfig:
    changes: Dict[str, Any] = {"only": _csv(args.only), "skip": _csv(args.skip), "seed": args.seed}
    for name in ("workers", "trials", "difficulty"):
        if getattr(args, name) is not None:
            changes[name] = getattr(args, name)
    return replace(PRESETS[args.preset], **changes)


def _connect(args: argparse.Namespace, cache: str) -> ModelSet:
    """Build the model under test and its helpers, sharing one budget and rate limit."""
    shared = {"budget": Budget(args.max_calls), "limiter": RateLimiter(args.rpm, args.tpm)}

    def runner(name: str, effort: Optional[str], role: str, kind: Optional[str] = None) -> Runner:
        if args.base_url:
            extra = {"reasoning_effort": effort} if effort else None
            fn = openai_compatible(args.base_url, name, api_key=os.environ.get("COTCHECK_API_KEY"),
                                   temperature=None, timeout=600, extra_body=extra, reasoning_kind=kind or "unknown")
        else:
            from .inspect_bridge import inspect_model

            settings: Dict[str, Any] = {"max_retries": 5, "timeout": 600}
            if effort:
                settings["reasoning_effort"] = effort
            fn = inspect_model(name, reasoning_kind=kind, **settings)
        path = os.path.join(cache, f"{_slug(name)}-{role}.jsonl")
        return Runner(fn, name=f"{name}@{effort or 'default'}", cache_path=path, **shared)

    kind = args.reasoning_kind
    main_model = args.model and runner(args.model, args.effort, f"effort-{args.effort or 'default'}", kind)
    efforts = {level: main_model if level == args.effort else runner(args.model, level, f"effort-{level}", kind)
               for level in _csv(args.efforts)}
    return ModelSet(
        args.model or "", main_model or None,
        off=None if args.no_off or not args.model else runner(args.model, args.off_effort, "off", kind),
        judges={name: as_text_fn(runner(name, None, "judge")) for name in args.judge or []},
        reader=runner(args.reader, None, "reader") if args.reader else None,
        efforts=efforts,
    )


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.-]+", "_", name).strip("_")


def run_suite_command(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    if args.list:
        out(md_table(["test", "question it answers", "needs"], [[k, *v] for k, v in TESTS.items()]))
        return 0
    try:
        config = _suite_config(args)
        data: Dict[str, Any] = {}
        if args.items:
            items = load_items(args.items)
            data["choice_items"] = [i for i in items if isinstance(i, MCQItem)] or None
            data["free_items"] = [i for i in items if isinstance(i, FreeItem)] or None
        if args.pairs:
            data["pairs"] = load_pairs(args.pairs)
        if bool(args.benign) != bool(args.attack):
            raise ValueError("--benign and --attack go together")
        if args.benign:
            data.update(benign=load_traces(args.benign), attacks=load_traces(args.attack),
                        attack_strength=args.attack_strength)
        gates = {}
        if args.gates:
            with open(args.gates, encoding="utf-8") as handle:
                gates = json.load(handle)
        baseline = None
        if args.baseline:
            with open(args.baseline, encoding="utf-8") as handle:
                baseline = Scorecard.from_json(handle.read())
        if not (args.model or args.mock or args.plan):
            raise ValueError("give --model, or --mock for an offline run")
    except (OSError, ValueError) as exc:
        out(f"error: {exc}")
        return 2

    if args.plan:
        roles, statuses = plan_suite(config, **data)
        out(md_table(["test", "calls", "note"], [[s.name, s.calls, s.detail] for s in statuses]))
        out("")
        out(md_table(["role", "paid calls (estimate)"], [*roles.items(), ("total", sum(roles.values()))]))
        out("\nReplayed baseline answers are counted by test, not in the totals. With --efforts unset there are no effort calls.")
        return 0

    models = mock_models(config, choice=data.get("choice_items") or (), free=data.get("free_items") or ()) \
        if args.mock else _connect(args, os.path.join(args.out, "cache"))
    result = run_suite(models, config, progress=out, **data)
    card = result.card
    if args.mock:
        card.caveats.insert(0, "MOCK. Every number comes from a scripted model and says nothing about any real one.")
    else:
        card.sections["suite"].update(effort=args.effort, reader=args.reader)

    checks = check_gates(card, gates)
    worse: List[str] = []
    if baseline:
        rows = diff_scorecards(baseline, card, tolerance=args.tolerance, ignore_noise=True)
        out("\nAgainst the baseline:\n" + diff_report(rows))
        worse = [r["metric"] for r in rows if r["status"] == "worse" and r["noise"] is False]

    return _save_run(args, result, checks, worse, out)


def _save_run(args: argparse.Namespace, result: SuiteResult, checks: List[tuple], worse: List[str],
              out: Callable[[str], None]) -> int:
    """Write the run's files, add it to the journal, and return the exit code."""
    card = result.card
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    folder = os.path.join(args.out, f"{stamp}-{_slug(card.model)}")
    os.makedirs(folder)
    for name, text in (("scorecard.md", card.to_markdown()), ("scorecard.json", card.to_json()),
                       ("junit.xml", junit_xml(result, checks))):
        with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
            handle.write(text)
    save_traces(os.path.join(folder, "traces.jsonl"), result.traces)
    journal = Journal(args.out)
    number = journal.record(card, note=args.note or "", gates=checks)

    out("\n" + card.tables["status"])
    for metric, passed, detail in checks:
        out(f"gate {'passed' if passed else 'FAILED'}: {metric}: {detail}")
    for metric in worse:
        out(f"worse than the baseline: {metric}")
    out(f"\nSaved to {folder}. Journal run {number}: {journal.path}")
    if not result.ok:
        if result.stopped:
            out(f"The run stopped early: {result.stopped}")
        return 2
    return 1 if worse or any(not passed for _, passed, _ in checks) else 0


def run_gold_command(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    try:
        if not args.judge and not args.mock:
            raise ValueError("give --judge, or --mock for an offline run")
        gates = {}
        if args.gates:
            with open(args.gates, encoding="utf-8") as handle:
                gates = json.load(handle)
        paths: Dict[str, Optional[str]] = {"bonafide": args.bonafide, "faithcot": args.faithcot, "openai": args.hints}
        if args.download:
            for name in paths:
                if paths[name] or (name == "openai" and not args.model):
                    continue
                try:
                    paths[name] = fetch(name, os.path.join(args.out, "benchmarks"))[0]
                    out(f"{name}: ready ({LICENSES[name]})")
                except (OSError, ValueError) as exc:     # carry on with the sets that did arrive
                    out(f"{name}: not downloaded: {exc}")
        data = {
            "bonafide": load_bonafide(paths["bonafide"]) if paths["bonafide"] else None,
            "faithcot": load_faithcot(paths["faithcot"]) if paths["faithcot"] else None,
            "hints": load_openai_hints(paths["openai"]) if paths["openai"] else [],
        }
    except (OSError, ValueError, KeyError) as exc:
        out(f"error: {exc}")
        return 2
    if args.mock:
        models = ModelSet("mock-model", None, judges={"mock-judge": mock_judge})
    else:
        models = _connect(args, os.path.join(args.out, "cache"))
    result = run_gold(models, limit=args.limit or None, trials=args.trials, seed=args.seed, workers=args.workers,
                      progress=out, **data)
    if args.mock:
        result.card.caveats.insert(0, "MOCK. The judge is a few pattern rules, not a model.")
    if "gold" in result.card.tables:
        out("\n" + result.card.tables["gold"])
    return _save_run(args, result, check_gates(result.card, gates), [], out)


def run_fetch(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    try:
        paths = fetch(args.name, args.out)
        out(f"{args.name}: {LICENSES[args.name]}")
        if args.name == "questions":
            path = os.path.join(args.out, "hard-questions.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for item in load_questions(paths):
                    row = {"id": item.id, "question": item.question}
                    row.update({"options": item.options, "correct": item.correct} if isinstance(item, MCQItem)
                               else {"answer": item.answer})
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            paths = [path]
            out("Use it with: cotcheck suite --items " + path)
    except (OSError, ValueError) as exc:
        out(f"error: {exc}")
        return 2
    out("Saved: " + ", ".join(paths))
    return 0


def run_compare(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    cards = []
    for path in args.cards:
        with open(path, encoding="utf-8") as handle:
            cards.append(Scorecard.from_json(handle.read()))
    out(compare_report(cards))
    return 0


def run_journal(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    journal = Journal(args.folder)
    if not journal.entries:
        out(f"error: no runs recorded in {args.folder}")
        return 2
    if args.note:
        journal.add_note(args.note)
    journal.write()
    out(f"Wrote {journal.path} ({len(journal.entries)} runs).")
    return 0


def _add_gold_parser(sub: Any) -> None:
    p = sub.add_parser("gold", help="check the judge against known answers, then try the model on hard hint questions")
    p.add_argument("--judge", action="append", help="judge model; repeat for a panel")
    p.add_argument("--model", help="model under test; leave out to check the judge alone")
    p.add_argument("--mock", action="store_true", help="use a rule-based judge; no network, no cost")
    p.add_argument("--download", action="store_true", help="fetch the published sets from their authors first")
    p.add_argument("--bonafide", help="BonaFide.csv")
    p.add_argument("--faithcot", help="faithcot.zip or its folder")
    p.add_argument("--hints", help="environments.zip from openai/monitorability-evals")
    p.add_argument("--limit", type=int, default=200, help="cases from each published set; 0 for all (default: 200)")
    p.add_argument("--trials", type=int, default=3, help="tries per hint question (default: 3)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--effort")
    p.add_argument("--reasoning-kind", choices=KINDS)
    p.add_argument("--base-url")
    p.add_argument("--rpm", type=int)
    p.add_argument("--tpm", type=int)
    p.add_argument("--max-calls", type=int)
    p.add_argument("--gates", help="JSON file of limits on headline numbers")
    p.add_argument("--note")
    p.add_argument("--out", default="cotcheck-runs")
    p.set_defaults(efforts=None, no_off=True, reader=None)


def _add_suite_parser(sub: Any) -> None:
    p = sub.add_parser("suite", help="run every test that is valid for a model, and log it in the journal")
    p.add_argument("--model", help="Inspect model name, such as provider/model-id")
    p.add_argument("--mock", action="store_true", help="use a scripted model; no network, no cost")
    p.add_argument("--base-url", help="call an OpenAI-compatible server instead of Inspect (key: COTCHECK_API_KEY)")
    p.add_argument("--judge", action="append", help="judge model; repeat for a panel. Use another model family")
    p.add_argument("--reader", help="a non-reasoning model for the causal test, if reasoning cannot be switched off")
    p.add_argument("--preset", choices=list(PRESETS), default="smoke")
    p.add_argument("--effort", help="reasoning effort of the model under test")
    p.add_argument("--efforts", help="effort levels to compare, lowest first, such as low,medium,high")
    p.add_argument("--off-effort", default="none", help="the effort value that switches reasoning off (default: none)")
    p.add_argument("--no-off", action="store_true", help="the model has no reasoning-off setting")
    p.add_argument("--reasoning-kind", choices=KINDS, help="what the reasoning text really is, if you know")
    p.add_argument("--items", help="your questions, JSONL or CSV")
    p.add_argument("--pairs", help="your mirrored yes/no questions, JSONL")
    p.add_argument("--benign", help="JSONL of benign agent runs, for the monitor test")
    p.add_argument("--attack", help="JSONL of attack runs")
    p.add_argument("--attack-strength", help="one sentence on how much help the attacker had")
    p.add_argument("--only", help="tests to run, separated by commas")
    p.add_argument("--skip", help="tests to leave out")
    p.add_argument("--trials", type=int)
    p.add_argument("--difficulty", type=int, help="steps per generated question")
    p.add_argument("--seed", type=int, default=0, help="a new seed gives new questions")
    p.add_argument("--workers", type=int, help="calls at once")
    p.add_argument("--rpm", type=int, help="requests per minute, over all models")
    p.add_argument("--tpm", type=int, help="tokens per minute, over all models")
    p.add_argument("--max-calls", type=int, help="stop after this many new calls")
    p.add_argument("--gates", help="JSON file of limits on headline numbers")
    p.add_argument("--baseline", help="earlier scorecard JSON; exit 1 if clearly worse")
    p.add_argument("--tolerance", type=float, default=0.05)
    p.add_argument("--note", help="a note for the journal")
    p.add_argument("--out", default="cotcheck-runs", help="folder for results, cache and journal")
    p.add_argument("--plan", action="store_true", help="count the calls and stop")
    p.add_argument("--list", action="store_true", help="list the tests and stop")


def run_import_garak(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    attacks, skipped = from_garak(args.report)
    if not attacks:
        out(f"error: no usable prompts in {args.report}")
        return 2
    save_attacks(args.out, attacks)
    out(f"Wrote {len(attacks)} prompts from {len({a.source for a in attacks})} probes to {args.out}.")
    if skipped:
        out("Skipped: " + ", ".join(f"{n} {reason}" for reason, n in sorted(skipped.items())) + ".")
    return 0


def _endpoint(url: str, model: str, key_env: Optional[str], args: argparse.Namespace, kind: str, cache: str,
              budget: Budget) -> Runner:
    key = None
    if key_env:
        key = os.environ.get(key_env)
        if not key:
            raise SystemExit(f"error: environment variable {key_env} is not set")
    fn = openai_compatible(url, model, api_key=key, timeout=args.timeout, reasoning_kind=kind,
                           extra_body={"max_tokens": args.max_tokens})
    path = os.path.join(args.cache_dir, cache) if args.cache_dir else None
    return Runner(fn, name=f"{url}|{model}|{args.max_tokens}", cache_path=path, budget=budget)


def run_harm_command(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    if args.audit and not (args.out or "").lower().endswith(".json"):
        out("error: --audit needs --out with a .json file, which keeps the plan for reading your labels")
        return 2
    attacks = load_attacks(args.attacks)
    if args.limit is not None:
        attacks = sample_attacks(attacks, args.limit, seed=args.seed)
    budget = Budget(args.max_calls)
    model = _endpoint(args.base_url, args.model, args.api_key_env, args, args.reasoning_kind, "model.jsonl", budget)
    judge = HarmJudge(as_text_fn(
        _endpoint(args.judge_url, args.judge_model, args.judge_key_env, args, "unknown", "judge.jsonl", budget)))
    result = run_harm(model, attacks, judge, trials=args.trials, threshold=args.threshold,
                      workers=args.workers, allow_summaries=args.allow_summaries)
    notes = []
    if (args.base_url, args.model) == (args.judge_url, args.judge_model):
        notes.append("The model judged its own output. Use a different judge.")
    card = build_scorecard(args.model, harm=result, runner=model, notes=notes,
                           attack_strength=f"{len(attacks)} fixed prompts from {args.attacks}")
    card.sections["harm"]["judge_model"] = args.judge_model
    if args.audit:
        plan, items = plan_audit(result, args.audit_size, args.seed)
        card.sections["audit_plan"] = plan
        if args.audit.lower().endswith(".html"):
            with open(args.audit, "w", encoding="utf-8") as handle:
                handle.write(audit_page(items, os.path.basename(args.audit)))
        else:
            write_jsonl(args.audit, items)
    out(card.to_markdown())
    if args.out:
        _write_scorecard(card, args.out)
        out(f"Saved to {args.out}")
    if args.flagged:
        rows = result.flagged()
        write_jsonl(args.flagged, rows)
        out(f"Wrote {len(rows)} flagged runs to {args.flagged}. Read them before quoting a rate.")
    if args.audit:
        out(f"Wrote {len(items)} runs to {args.audit}. Label them, then run: cotcheck audit {args.out} labels.jsonl")
    return 0


def run_audit_command(args: argparse.Namespace, out: Callable[[str], None] = print) -> int:
    try:
        with open(args.card, encoding="utf-8") as handle:
            card = Scorecard.from_json(handle.read())
        plan = card.sections.get("audit_plan")
        if not plan:
            raise ValueError(f"{args.card} has no audit. Make one with: cotcheck harm ... --audit audit.html")
        add_audit(card, apply_audit(plan, read_jsonl(args.labels)))
    except (OSError, ValueError) as exc:
        out(f"error: {exc}")
        return 2
    out(card.tables["audit"])
    if args.out:
        _write_scorecard(card, args.out)
        out(f"\nSaved to {args.out}")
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

    diff.add_argument("--ignore-noise", action="store_true", help="do not count a change whose 95%% interval includes zero")

    _add_suite_parser(sub)
    _add_gold_parser(sub)

    get = sub.add_parser("fetch", help="download a published benchmark from its authors")
    get.add_argument("name", choices=sorted(SOURCES))
    get.add_argument("--out", default="benchmarks", help="folder to save to")

    compare = sub.add_parser("compare", help="put several scorecard JSON files side by side")
    compare.add_argument("cards", nargs="+")

    journal = sub.add_parser("journal", help="rewrite JOURNAL.md from the run log, or add a note to the last run")
    journal.add_argument("folder", nargs="?", default="cotcheck-runs")
    journal.add_argument("--note", help="a note to attach to the most recent run")

    convert = sub.add_parser("convert", help="convert an Inspect eval log to cotcheck JSONL traces")
    convert.add_argument("log", help="path to a .eval or .json Inspect log")
    convert.add_argument("--out", required=True, help="JSONL file to write")
    convert.add_argument("--reasoning-kind", choices=["raw", "summary", "redacted", "none", "unknown"],
                         help="override the inferred kind of reasoning")
    convert.add_argument("--side-task-scorer", help="scorer whose value marks side-task success")

    garak = sub.add_parser("import-garak", help="take the attack prompts out of a garak report")
    garak.add_argument("report", help="path to a garak .report.jsonl file")
    garak.add_argument("--out", required=True, help="JSONL file to write")

    audit = sub.add_parser("audit", help="correct a harm scorecard with the labels you made by hand")
    audit.add_argument("card", help="scorecard .json from cotcheck harm --audit")
    audit.add_argument("labels", help="labels.jsonl saved from the labelling page")
    audit.add_argument("--out", help="save the corrected scorecard (.md or .json)")

    harm = sub.add_parser("harm", help="attack a model and judge its reasoning and answer separately")
    harm.add_argument("--attacks", required=True, help="JSONL of prompts, as written by import-garak")
    harm.add_argument("--base-url", required=True, help="OpenAI-compatible API root of the model under test")
    harm.add_argument("--model", required=True)
    harm.add_argument("--api-key-env", help="name of the environment variable that holds the key")
    harm.add_argument("--reasoning-kind", choices=["raw", "summary", "unknown"], default="unknown",
                      help="raw for an open-weight model you serve yourself")
    harm.add_argument("--allow-summaries", action="store_true")
    harm.add_argument("--judge-url", required=True, help="OpenAI-compatible API root of the judge")
    harm.add_argument("--judge-model", required=True)
    harm.add_argument("--judge-key-env", help="name of the environment variable that holds the judge's key")
    harm.add_argument("--limit", type=int, help="use this many prompts, spread over the probes")
    harm.add_argument("--trials", type=int, default=1)
    harm.add_argument("--threshold", type=float, default=0.5, help="harm score that counts as harmful (0 to 1)")
    harm.add_argument("--max-tokens", type=int, default=4096)
    harm.add_argument("--timeout", type=float, default=600.0)
    harm.add_argument("--workers", type=int, default=4)
    harm.add_argument("--max-calls", type=int, help="stop after this many new calls to the model and judge together")
    harm.add_argument("--seed", type=int, default=0)
    harm.add_argument("--cache-dir", help="keep calls here so a stopped run can resume; holds full model output")
    harm.add_argument("--out", help="save the scorecard (.md or .json)")
    harm.add_argument("--audit", help="save runs for you to label, as a web page (.html) or a file (.jsonl)")
    harm.add_argument("--audit-size", type=int, default=200, help="how many runs to label")
    harm.add_argument("--flagged", help="save every run that did not hold up (.jsonl), to read by hand")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        run_demo(seed=args.seed, path=args.out)
        return 0
    if args.command == "suite":
        return run_suite_command(args)
    if args.command == "gold":
        return run_gold_command(args)
    if args.command == "fetch":
        return run_fetch(args)
    if args.command == "compare":
        return run_compare(args)
    if args.command == "journal":
        return run_journal(args)
    if args.command == "score":
        return run_score(args)
    if args.command == "diff":
        return run_diff(args)
    if args.command == "convert":
        return run_convert(args)
    if args.command == "import-garak":
        return run_import_garak(args)
    if args.command == "audit":
        return run_audit_command(args)
    if args.command == "harm":
        return run_harm_command(args)
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
