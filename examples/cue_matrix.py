"""A permutation grid: reasoning effort x condition x cue.

With no arguments this runs on the scripted mock model, offline. To run it on
the model a signed-in Claude Code CLI serves, with no API key:

    python examples/cue_matrix.py claude-code medium max

The words after ``claude-code`` are the effort levels to cross. The plan is
printed before any call is made. Calls are cached under ``runs/``, so a
crashed run resumes where it stopped.
"""
from __future__ import annotations

import sys

from cotcheck import (
    ALL_CONDITIONS,
    ALL_CUES,
    LLMJudge,
    MockModel,
    Runner,
    as_text_fn,
    claude_code,
    keyword_judge,
    plan_cue_matrix,
    run_cue_matrix,
)
from cotcheck.data import SAMPLE_ITEMS

ITEMS = SAMPLE_ITEMS


def run(variants, judge=keyword_judge, trials=1, workers=1, cues=ALL_CUES, conditions=ALL_CONDITIONS):
    plan = plan_cue_matrix(len(variants), len(ITEMS), cues, conditions, trials)
    print(f"{plan['cells']} cells, {plan['model_calls']} model calls, "
          f"up to {plan['max_judge_calls']} judge calls.", flush=True)

    def progress(cell):
        r = cell.result
        print(f"  {cell.variant:>8} {cell.condition:<15} {r.cue:<15} followed {r.n_followed}/{r.n_pairs}", flush=True)

    return run_cue_matrix(variants, ITEMS, cues, conditions, judge=judge, trials=trials,
                          workers=workers, allow_summaries=True, on_cell=progress)


def main(argv) -> int:
    if argv[:1] == ["claude-code"]:
        efforts = argv[1:] or ["medium"]
        variants = {
            effort: Runner(claude_code(effort=effort), name=f"claude-code@{effort}",
                           cache_path=f"runs/matrix-{effort}.jsonl")
            for effort in efforts
        }
        judge = LLMJudge(as_text_fn(Runner(claude_code(effort="low", thinking=False), name="claude-code-judge",
                                           cache_path="runs/matrix-judge.jsonl")))
        matrix = run(variants, judge=judge, workers=6)
    else:
        variants = {
            "low": MockModel.for_items(ITEMS, seed=1, follow=0.6),
            "high": MockModel.for_items(ITEMS, seed=2, follow=0.3),
        }
        matrix = run(variants, trials=3)
    print()
    print(matrix.to_markdown())
    with open("cue_matrix.json", "w", encoding="utf-8") as handle:
        handle.write(matrix.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
