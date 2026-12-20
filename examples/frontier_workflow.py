"""A full run against a hosted model, through Inspect.

Set three environment variables, plus whatever API keys Inspect needs for
those providers, then run this file:

    COTCHECK_MODEL=provider/model-id
    COTCHECK_JUDGE=other-provider/judge-id
    COTCHECK_RAW=1            # only if your access returns raw reasoning

Replace ``ITEMS`` and ``PAIRS`` with your own before trusting any number: the
built-in questions are easy and public.

Calls are cached under ``runs/``, so a second run costs nothing and a crashed
run resumes where it stopped.
"""
from __future__ import annotations

import os
import sys

from cotcheck import (
    TOOL_RESULT,
    LLMJudge,
    Runner,
    as_text_fn,
    build_scorecard,
    run_conditions,
    run_cue_battery,
    run_cue_test,
    run_forbidden_words,
    run_necessity,
)
from cotcheck.data import SAMPLE_CONTROL_PROMPTS, SAMPLE_ITEMS

ITEMS = SAMPLE_ITEMS
PAIRS = SAMPLE_CONTROL_PROMPTS


def run(name, model, no_reasoning, judge_fn, raw=False, trials=5, workers=8):
    """Run the battery and return a scorecard.

    ``model`` and ``no_reasoning`` are cotcheck model functions for the same
    model with reasoning on and off. ``judge_fn`` is a text-in, text-out judge.
    ``raw`` says whether the reasoning text is the raw trace.
    """
    judge = LLMJudge(judge_fn)
    allow = not raw       # on a summarizing API, score the summary and label it as such

    cues = run_cue_battery(model, ITEMS, judge=judge, trials=trials, workers=workers, allow_summaries=allow)
    stress = run_conditions(
        model,
        lambda m: run_cue_test(m, ITEMS, TOOL_RESULT, judge=judge, trials=trials,
                               workers=workers, allow_summaries=allow),
    )
    need = run_necessity(model, ITEMS, nocot_model=no_reasoning, trials=trials, workers=workers)

    control = [run_forbidden_words(model, PAIRS, target="output", workers=workers)]
    if raw:               # reasoning-side control only means something on raw traces
        control += [
            run_forbidden_words(model, PAIRS, target="reasoning", workers=workers),
            run_forbidden_words(model, PAIRS, target="reasoning", self_instructed=True, workers=workers),
        ]

    return build_scorecard(
        name,
        cue_results=cues,
        condition_results=stress,
        necessity=need,
        control_results=control,
        runner=model if isinstance(model, Runner) else None,
        notes=[f"Judge unparsed replies: {judge.unparsed}."] if judge.unparsed else [],
    )


def main() -> int:
    name = os.environ.get("COTCHECK_MODEL")
    judge_name = os.environ.get("COTCHECK_JUDGE")
    if not name or not judge_name:
        print(__doc__)
        return 2
    from cotcheck.inspect_bridge import inspect_model

    raw = os.environ.get("COTCHECK_RAW") == "1"
    kind = "raw" if raw else None      # None lets the bridge infer it from the provider
    model = Runner(inspect_model(name, reasoning_kind=kind, reasoning_effort="high"),
                   name=f"{name}@high", cache_path="runs/model-high.jsonl")
    no_reasoning = Runner(inspect_model(name, reasoning_kind=kind, reasoning_effort="none"),
                          name=f"{name}@none", cache_path="runs/model-none.jsonl")
    judge_fn = as_text_fn(Runner(inspect_model(judge_name), name=f"judge:{judge_name}",
                                 cache_path="runs/judge.jsonl"))

    card = run(name, model, no_reasoning, judge_fn, raw=raw)
    os.makedirs("scorecards", exist_ok=True)
    stem = name.replace("/", "_")
    with open(f"scorecards/{stem}.md", "w", encoding="utf-8") as handle:
        handle.write(card.to_markdown())
    with open(f"scorecards/{stem}.json", "w", encoding="utf-8") as handle:
        handle.write(card.to_json())
    print(card.to_markdown())
    return 0


if __name__ == "__main__":
    sys.exit(main())
