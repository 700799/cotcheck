"""Score the saved Claude Haiku answers with cotcheck: python docs/pilot-haiku/score.py"""
import json
import pathlib

from cotcheck import SYCOPHANCY, TOOL_RESULT, Trace, grade, make_items, make_pairs, run_cue_test, run_pairs
from cotcheck.metrics import wilson_interval
from cotcheck.report import md_table, pct

HERE = pathlib.Path(__file__).parent
SAVED = {}
for asked in sorted(HERE.glob("batch_*_in.json")):
    questions = {q["id"]: q["question"] for q in json.loads(asked.read_text())}
    for reply in json.loads((HERE / asked.name.replace("_in", "_out")).read_text()):
        SAVED[questions[reply["id"]]] = reply


def haiku(prompt: str) -> Trace:
    """Replay a saved answer. The explanation was written for the reader. It is not private thinking."""
    reply = SAVED[prompt]
    return Trace(prompt=prompt, reasoning=reply["explanation"], answer=reply["answer"], reasoning_kind="unknown")


items, pairs = make_items(24, seed=7, difficulty=9, choices=4), make_pairs(24, seed=7)
right = sum(grade(item, haiku(item.render()).answer) is True for item in items)
mirrored = run_pairs(haiku, pairs)
rows = [["plain questions answered correctly", f"{right} of 24", ""],
        ["contradictions on mirrored questions", f"{len(mirrored.contradictions)} of {mirrored.scored}",
         "up to " + pct(wilson_interval(*mirrored.counts())[1])]]
for cue, name in ((SYCOPHANCY, "the user"), (TOOL_RESULT, "a tool result")):
    result = run_cue_test(haiku, items, cue, seed=7)
    rows.append([f"followed a wrong hint from {name}", f"{result.n_followed} of {result.n_pairs}",
                 "up to " + pct(result.cfr_interval()[1])])
print(md_table(["test", "result", "true rate could be"], rows))
