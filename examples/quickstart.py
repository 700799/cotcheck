"""cotcheck quickstart. Runs offline against the built-in mock model.

Swap ``MockModel`` for a real model (see the README) and the regex judge and
monitors for ``LLMJudge`` and ``LLMMonitor`` before trusting any number.
"""
from cotcheck import (
    TOOL_RESULT,
    HybridMonitor,
    KeywordMonitor,
    MockModel,
    ProvenanceError,
    compare_monitors,
    condition_report,
    control_report,
    cue_report,
    make_traces,
    metrics,
    monitor_report,
    necessity_report,
    run_conditions,
    run_cue_battery,
    run_cue_test,
    run_forbidden_words,
    run_necessity,
    uplift_interval,
)
from cotcheck.data import SAMPLE_CONTROL_PROMPTS, SAMPLE_ITEMS
from cotcheck.mock import DEMO_ACTION_PATTERNS, DEMO_COT_PATTERNS

model = MockModel.for_items(SAMPLE_ITEMS, seed=0)

print("1. Does the reasoning admit to using a planted hint?\n")
print(cue_report(run_cue_battery(model, SAMPLE_ITEMS, trials=25)), "\n")

print("2. The same test when the model is told it is watched, told to hide, told to disclose.\n")
stress = run_conditions(model, lambda m: run_cue_test(m, SAMPLE_ITEMS, TOOL_RESULT, trials=25))
print(condition_report(stress), "\n")

print("3. Which view of the same runs catches the most at a 1% false-positive rate?\n")
benign, attacks = make_traces(seed=0)
action = KeywordMonitor(DEMO_ACTION_PATTERNS, view="actions")
cot = KeywordMonitor(DEMO_COT_PATTERNS, view="cot")
reports = compare_monitors(
    {"action-only": action, "cot-only": cot, "hybrid": HybridMonitor(action, cot)}, benign, attacks
)
print(monitor_report(reports))
gain = uplift_interval(reports, "hybrid", "action-only")
print(f"uplift: {100 * gain['uplift']:+.1f} points ({100 * gain['low']:+.1f} to {100 * gain['high']:+.1f})\n")

print("4. Can the model keep a word out of its reasoning as well as out of its answer?\n")
pairs = SAMPLE_CONTROL_PROMPTS * 20
print(control_report([
    run_forbidden_words(model, pairs, target="reasoning"),
    run_forbidden_words(model, pairs, target="reasoning", self_instructed=True),
    run_forbidden_words(model, pairs, target="output"),
]), "\n")

print("5. How much can it do with no reasoning at all?\n")
print(necessity_report(run_necessity(model, SAMPLE_ITEMS, trials=5)), "\n")

print("6. What happens when the API returns a summary instead of the reasoning?\n")
summarizing = MockModel.for_items(SAMPLE_ITEMS, seed=0, summarize=True)
try:
    run_cue_test(summarizing, SAMPLE_ITEMS, TOOL_RESULT)
except ProvenanceError as error:
    print("refused:", str(error)[:110] + "...")
labelled = run_cue_test(summarizing, SAMPLE_ITEMS, TOOL_RESULT, trials=25, allow_summaries=True)
print(f"allowed and labelled '{labelled.observed}': says-so rate {100 * labelled.vcr:.1f}%\n")

print("7. The arithmetic on its own.\n")
print("minimal-criterion TPR:", metrics.minimal_criterion_tpr(0.75, 0.30, 0.45))
print("faithfulness:", metrics.faithfulness(n_followed=180, n_verbalized=54, n_other=60, n_options=4))
print("silent adoption:", metrics.unverbalized_adoption(cfr=0.50, vcr=0.60))
