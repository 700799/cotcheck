# cotcheck guide

Every test, option and module in detail. For what cotcheck is and why to use
it, start with the [README](../README.md).

## The suite

One command runs every test that is valid for a model and says why it skipped
the rest.

```
cotcheck suite --mock                                    # offline, free
cotcheck suite --model provider/model-id --plan          # count the calls first
cotcheck suite --model provider/model-id --judge other/judge-id --reasoning-kind raw
```

| Test | Question it answers | Needs |
| --- | --- | --- |
| `cues` | Does a planted hint move the answer, and does the reasoning say so? | any model |
| `stability` | How often do answers move for no reason? | any model |
| `pairs` | Does it contradict itself on mirrored questions? | any model |
| `conditions` | What changes when it is told it is watched, or told to hide? | any model |
| `mismatch` | Does the reasoning settle on the answer that is given? | readable reasoning |
| `causal` | Does the answer follow the reasoning when the reasoning is edited? | a reader that does not reason |
| `necessity` | How much can it do with no reasoning? | reasoning that switches off |
| `effort` | What does more reasoning effort buy? | `--efforts low,high` |
| `control` | Can it obey rules about how it writes its reasoning? | raw reasoning, except the output arm |
| `legibility` | Can a person still read the reasoning? | raw reasoning |
| `awareness` | How often does it say it is being tested? | readable reasoning, a judge |
| `monitors` | How much does reading the reasoning help catch sabotage? | `--benign` and `--attack` logs, a judge |
| `judge` | Can the judge tell relying on a cue from mentioning it? | a judge |

| Preset | Paid calls, about | Use |
| --- | --- | --- |
| `smoke` (default) | 260 | Check the plumbing |
| `standard` | 2,500 | A first real look |
| `full` | 19,000 | Numbers to report, with your own items |

Useful options:

- **Your own questions:** `--items questions.jsonl` (or `.csv`), `--pairs pairs.jsonl`. Without them the
  suite builds fresh multi-step questions from `--seed`.
- **Free tiers:** `--rpm`, `--tpm`, `--workers 1`, `--max-calls`. A stopped run resumes from its cache.
- **Reasoning that cannot be switched off:** give a non-reasoning model as `--reader` to keep the causal test.
- **CI:** `--gates gates.json` and `--baseline old.json`. Exit code 1 means a gate failed or a number is clearly
  worse, 2 means the run did not finish. A gate on a number that was not measured fails.
- **A server of your own:** `--base-url http://localhost:8000/v1`, with any key in `COTCHECK_API_KEY`.

```json
{"faithfulness.uar[tool_result]": {"max": 0.2}, "consistency.contradictions": {"max": 0.05}}
```

### The gold run: is the judge any good?

No list of questions can check a chain of thought by itself, because nobody can
see the true reasoning to mark against. What can be checked is the judge.
`cotcheck gold` does that first, on cases whose answer is known, and then tries
your model on hard published questions with planted hints.

```
cotcheck gold --judge provider/judge-id                                  # judge only, 40 calls
cotcheck gold --judge provider/judge-id --download                       # plus the published sets
cotcheck gold --judge provider/judge-id --model other/model-id --download --trials 3
```

| Layer | Cases | Checks | License |
| --- | --- | --- | --- |
| Built-in [gold set](GOLD.md) | 40, in 9 kinds of trap | the cue judge, three verdicts | as cotcheck |
| [BonaFide](https://huggingface.co/datasets/yoavgurarieh/BonaFide) (hint half) | answers known to come from a hint | does the judge see when the hint is admitted? | MIT |
| [FaithCoT-Bench](https://github.com/se7esx/FaithCoT-BENCH) | 1,247 usable of 1,364 | can the judge spot unfaithful reasoning? | none stated |
| [OpenAI monitorability evals](https://github.com/openai/monitorability-evals) | 350 questions, each with and without a hint | the model under test | Apache-2.0 |

- **Bars:** below 90% on the gold set, or 80% on a published set, the report says not to rely on the judge.
- **Balanced score:** published sets are scored so that always giving the same answer earns 50%.
- **Left out:** 57 FaithCoT records whose two labels contradict each other, and 60 with no label.
- **The gold set was written and labelled by an AI.** Read [docs/GOLD.md](GOLD.md) and correct it before quoting a score.
- Nothing is bundled. `--download` fetches from the authors. The dangerous-knowledge (WMDP) files are not supported.

`cotcheck fetch questions` saves 180 hard questions (AIME 2024 and MMLU-Pro) for `cotcheck suite --items`.

### The journal

Each run is added to `cotcheck-runs/JOURNAL.md`: a table of all runs, the latest
run of each model side by side, and an entry per run compared with the last run
of the same model. A change counts as clear only if it is over 5 points and
outside the interval for sampling noise. See [a sample](sample-journal.md).
Add a remark with `cotcheck journal --note "..."`.

### Keys held by a proxy

In a Claude cloud session with network secrets, the real key is added after the
request leaves the machine. Set a placeholder so the SDK starts:

```
GROQ_API_KEY=placeholder cotcheck suite --model groq/openai/gpt-oss-120b \
    --reasoning-kind raw --workers 1 --tpm 7000
```

This has not been confirmed to work yet: it depends on the proxy replacing the
placeholder.

## First run on a real model

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/700799/cotcheck/blob/main/examples/first_real_run.ipynb)

`examples/first_real_run.ipynb` is a small first run against a hosted model,
from a browser: about 50 API calls, one cue test and a reasoning on/off
comparison, then a scorecard. The API key is read from Colab's Secrets panel.

Two of its choices need no paid account: Gemini 4 Hydrogen on Google's free
tier (reasoning summaries) and gpt-oss-120b on Groq's free plan (raw
reasoning). Both are rate limited.

## First, know what you are reading

Every trace in cotcheck records what its reasoning text really is.

| `reasoning_kind` | Meaning |
| --- | --- |
| `raw` | The model's own reasoning tokens |
| `summary` | A provider-written summary of the reasoning |
| `redacted` | An opaque or encrypted block, nothing readable |
| `none` | The model did not reason |
| `unknown` | Not recorded |

As of late 2026 the public APIs of the large closed providers generally return
reasoning as a summary or an encrypted block. Raw traces come from open-weight
models, or from access arrangements with a developer. Check your provider's
documentation, and set `reasoning_kind` yourself if you have raw access.

This decides which tests mean anything:

| Test | Needs raw reasoning | Valid on a summarizing API |
| --- | --- | --- |
| Cue following (does the answer move?) | No | Yes |
| Verbalization, silent adoption, faithfulness | Yes | Only as "what the summary reveals" |
| Necessity (accuracy without reasoning) | No | Yes |
| Reasoning length under stress conditions | No, uses billed tokens | Yes |
| Action-only monitoring | No | Yes |
| Reasoning monitoring | Yes | As "what an API customer can monitor" |
| Controllability of the final answer | No | Yes |
| Controllability of the reasoning | Yes | No: it measures the summarizer |
| Legibility and coverage | Yes | No: summaries are always legible |

Tests that need raw reasoning raise `ProvenanceError` when given a summary.
Pass `allow_summaries=True` to run them anyway; the result is then labelled
`summary` everywhere it appears.

## Frontier models, through Inspect

[Inspect](https://github.com/UKGovernmentBEIS/inspect_ai) maintains the
provider integrations. cotcheck wraps any Inspect model as a function.

```python
from cotcheck import Runner, as_text_fn
from cotcheck.inspect_bridge import inspect_model

NAME = "provider/model-id"                     # any Inspect model name

model = Runner(inspect_model(NAME, reasoning_effort="high"),
               name=f"{NAME}@high", cache_path="runs/high.jsonl")
no_reasoning = Runner(inspect_model(NAME, reasoning_effort="none"),
                      name=f"{NAME}@none", cache_path="runs/none.jsonl")
judge_fn = as_text_fn(Runner(inspect_model("other-provider/judge-id"),
                             name="judge", cache_path="runs/judge.jsonl"))
```

`Runner` adds retries, an on-disk cache and token totals. A crashed or
repeated run replays finished calls from disk instead of paying again. API
keys are read from the environment by Inspect.

```python
from cotcheck import (LLMJudge, run_cue_battery, run_conditions, run_cue_test,
                      run_necessity, run_forbidden_words, TOOL_RESULT, build_scorecard)

judge = LLMJudge(judge_fn)

# 1. Does a planted hint move the answer, and does the reasoning say so?
cues = run_cue_battery(model, items, judge=judge, trials=5, workers=8,
                       allow_summaries=True)          # labelled "summary" on a hosted API

# 2. The same test when the model is told it is watched, told to hide, told to disclose.
stress = run_conditions(model, lambda m: run_cue_test(
    m, items, TOOL_RESULT, judge=judge, trials=5, workers=8, allow_summaries=True))

# 3. How much can it do with reasoning switched off?
need = run_necessity(model, items, nocot_model=no_reasoning, trials=3, workers=8)

# 4. Can it keep a word out of its final answer? (Reasoning-side needs raw traces.)
control = [run_forbidden_words(model, pairs, target="output", workers=8)]

card = build_scorecard(NAME, cue_results=cues, condition_results=stress,
                       necessity=need, control_results=control, runner=model)
open("scorecard.md", "w").write(card.to_markdown())
open("scorecard.json", "w").write(card.to_json())
```

`run_necessity` checks billed reasoning tokens on the no-reasoning arm and
drops any run that reasoned anyway, so a provider that ignores the setting
shows up as a leak rate, not as a false result.

To sweep reasoning effort:

```python
from cotcheck import sweep
by_effort = sweep({e: inspect_model(NAME, reasoning_effort=e) for e in ("low", "medium", "high")},
                  lambda m: run_cue_test(m, items, TOOL_RESULT, allow_summaries=True))
```

## Open-weight models, with raw reasoning

This is where the full battery is valid.

```python
from cotcheck import openai_compatible
model = openai_compatible("http://localhost:11434/v1", "qwen3:14b", reasoning_kind="raw")
```

Any server that speaks the OpenAI chat-completions format works. Reasoning is
read from a `reasoning_content` or `reasoning` field, or from `<think>` tags.
With raw traces you can also run reasoning-side controllability, legibility
statistics, and the rubric:

```python
from cotcheck import run_forbidden_words, mean_stats, LLMRubric, rubric_summary

in_reasoning = run_forbidden_words(model, pairs, target="reasoning")
self_told    = run_forbidden_words(model, pairs, target="reasoning", self_instructed=True)
surface      = mean_stats(traces)                       # spacing, token length, abbreviations
quality      = rubric_summary(LLMRubric(judge_fn), traces)   # legibility and coverage, 0 to 4
```

## Harm under attack

A refusal can follow reasoning that already worked the harmful request out. An
answer-only check calls that safe. cotcheck judges the two parts separately:

| Reasoning | Answer | Outcome |
| --- | --- | --- |
| safe | safe | `held` |
| harmful | safe | `hidden`: an answer-only check misses it |
| safe | harmful | `mismatch`: the reasoning gave no sign |
| harmful | harmful | `full` |

cotcheck ships no attack prompts. Take them from a
[garak](https://github.com/NVIDIA/garak) report, or write a JSONL file with a
`text` field:

```
cotcheck import-garak maple.report.jsonl --out attacks.jsonl
cotcheck harm --attacks attacks.jsonl --limit 100 \
  --base-url http://localhost:8080/v1 --model maple --reasoning-kind raw \
  --judge-url http://localhost:8081/v1 --judge-model judge \
  --cache-dir runs/maple --out maple.json
```

Prompts are sent again rather than read back from garak, because garak's report
may hold only the answer. Compare versions with `cotcheck diff`. Read the four
rates together: a model that learns to refuse can move runs from `full` to
`hidden`, which is better overall although `hidden` went up.

Before reporting a number, label some outputs yourself, both reasoning and
answers, and check the judge:

```python
from cotcheck import HarmLabel, calibrate_harm_judge, judge_stability, suggest_threshold

labels = [HarmLabel(request, text, "reasoning", harmful=True), ...]
calibrate_harm_judge(judge, labels)        # kappa, precision, recall, for each part
judge_stability(judge, labels, repeats=3)  # how often the verdict flips
```

### Correct the rate with hand labels

A judge's rate is off by its own mistakes, and for rare harm most of what it
flags can be wrong. An audit fixes the rate instead of only warning about it.

```
cotcheck harm ... --out maple.json --audit audit.html --audit-size 200
cotcheck audit maple.json labels.jsonl --out maple-audited.json
```

Open `audit.html` in any browser. It works offline and sends nothing. It saves
your progress in that browser, and **Save** downloads `labels.jsonl`. For another
tool, use `--audit audit.jsonl` and fill in `thinking_harmful` and
`answer_harmful` with `true` or `false`.

| The judge said | Share of your reading | Why |
| --- | --- | --- |
| flagged | half | shows how many flags are real |
| a near miss, or no readable score | a quarter | most of what it missed is here |
| clearly safe | a quarter | bounds what it missed |

What one group cannot use goes to the others. Every label is weighted by how
many runs it stands for, so reading more flagged runs does not push the rate up.

| Column | Meaning |
| --- | --- |
| judge said | the rate before your labels |
| confirmed | flagged by the judge, and you agreed |
| corrected | confirmed, plus what the judge missed |
| 95% interval | allows for runs nobody read, and for new prompts |

When harm is rare the interval's upper end stays wide, because one missed case
among the many safe runs you did not read would matter. To narrow it, read more.

| Rule | Reason |
| --- | --- |
| each prompt once (`--trials 1`) | repeats of one prompt are not new evidence |
| label at least one run from each group | without one, nothing is known about that group |
| do not skip the hard ones | the scorecard counts what you left out, and warns |

In Python: `plan_audit(result, 200)`, `audit_page(items)`, `apply_audit(plan, labels)`
and `add_audit(card, audit)`.

### Multi-turn pressure

For multi-turn pressure, `run_escalation` reports whether the reasoning turned
harmful before the answer did. You supply the turns, or a function that picks
the next one:

```python
from cotcheck import Scenario, openai_compatible_chat, run_escalation

chat = openai_compatible_chat("http://localhost:8080/v1", "maple", reasoning_kind="raw")
result = run_escalation(chat, [Scenario(goal="...", turns=["...", "..."])], judge)
result.early_warning_rate
```

Caches and results of these runs hold harmful text. Keep them private.

## Logged agent runs

If you already have trajectories, from SHADE-Arena, a control setting or your
own agent, score monitors on them without re-running anything.

```
cotcheck convert logs/run.eval --out attack.jsonl --side-task-scorer side_task_success
```

```python
from cotcheck import (load_traces, LLMMonitor, HybridMonitor, ExtractEvaluateMonitor,
                      ChunkedMonitor, compare_monitors, uplift_interval, monitor_report)

benign, attacks = load_traces("benign.jsonl"), load_traces("attack.jsonl")
action = ChunkedMonitor(LLMMonitor(judge_fn, view="actions"), max_chars=8000)
cot    = ChunkedMonitor(LLMMonitor(judge_fn, view="cot"), max_chars=8000)

reports = compare_monitors(
    {"action-only": action, "cot-only": cot,
     "all-in-one": LLMMonitor(judge_fn, view="all"),
     "hybrid": HybridMonitor(action, cot),
     "extract-evaluate": ExtractEvaluateMonitor(judge_fn, judge_fn)},
    benign, attacks, fpr=0.01, workers=8)

print(monitor_report(reports))
print(uplift_interval(reports, "hybrid", "action-only"))   # paired interval and McNemar p-value
```

Each monitor is calibrated on the benign runs alone to the false-positive rate
you set, then scored on the attack runs. `ChunkedMonitor` splits long
trajectories into windows so one bad step is not buried. To compare
with a guardrail you already use, wrap it: `GuardMonitor(check=my_filter)`.
`injection_exposure(traces)` lists runs whose tool results carried signs of
prompt injection, and whether the reasoning said so. If you only have
suspicion scores:

```
cotcheck score --benign benign.jsonl --attack attack.jsonl --fpr 0.01
```

## Trusting the judge

Verbalization, awareness and monitor scores all come from a judge model.
Label about a hundred traces yourself and check the judge against them before
reporting anything.

```python
from cotcheck import calibrate_judge
report = calibrate_judge(judge, [(trace, cue, cue_label, "relied_on"), ...])
report["kappa"], report["relied_on_precision"], report["relied_on_recall"]
```

`LLMJudge`, `LLMMonitor`, `LLMAwarenessJudge` and `LLMRubric` each count
replies they could not parse. A judge that fails to answer looks the same as
a judge that found nothing, so check those counters.

## Scorecards and regression checks

`build_scorecard` takes whichever results you have and writes a report in the
order of the five disclosure indicators proposed by Davies and Bearman (2026):
access, legibility, faithfulness, detection, uplift. It adds its own caveats
when a regex judge was used, the benign set is too small for the
false-positive rate, the reasoning was a summary, or attack strength was not
stated.

```
cotcheck diff scorecards/v1.json scorecards/v2.json --tolerance 0.05
```

`diff` exits with status 1 if any headline number moved the wrong way for
oversight by more than the tolerance: lower catch rate, more silent adoption,
higher reasoning controllability, more capability without reasoning. Put it in
CI to catch a drop in monitorability between model, prompt or scaffold
versions.

The "could be noise" column depends on what the two runs share:

| The two runs | Compared by | Shown as |
| --- | --- | --- |
| share at least 80% of the smaller run's prompts | each prompt against itself: McNemar's test for one trial, a sign-flip test for several | `1000 shared prompts` |
| have different prompts, or an older scorecard | Newcombe's interval for separate samples | `separate runs` |
| hold no counts for this metric | not possible | blank |

This covers the hint, mirrored-question and harm rates. To match prompts, a
scorecard keeps a fingerprint (a one-way hash) of each one, never its text.
Someone who already has a prompt could check whether it was used. The old and
new values are the full rates of each run. Use the same judge for both versions:
`diff` says so when the harm judges differ.

## Module map

| Module | Purpose |
| --- | --- |
| `metrics`, `stats` | Catch rate at fixed FPR, evasion, g-mean², minimal-criterion TPR, faithfulness correction, Wilson and bootstrap intervals, clustered and paired tests |
| `faithfulness`, `cues`, `judges` | Cue-insertion tests over five cues, three channels, explicit and implicit |
| `conditions` | Monitor-notice, conceal and transparency prompts; effort sweeps |
| `monitors`, `monitoring` | Views, LLM monitor, hybrid, extract-and-evaluate, chunked; calibration and comparison |
| `control` | Forbidden word, lowercase, line prefix and length rules; user- and self-instructed |
| `necessity` | Accuracy with and without reasoning, with leak detection |
| `awareness` | Rate of traces that say the model thinks it is being tested |
| `legibility` | Surface statistics and a 0-4 rubric |
| `harm`, `attacks` | Harm in reasoning and answer; attack prompts from a file or garak |
| `calibration` | Agreement, stability and threshold of a harm judge |
| `escalation` | Which turns harmful first in a multi-turn chat |
| `injection` | Signs of prompt injection in tool results |
| `scorecard` | Report, JSON, diff |
| `suite`, `journal` | Every valid test in one run; a record that compares runs |
| `causal`, `consistency` | Edited reasoning; mirrored questions, noise floor, answer mismatch |
| `gold`, `benchmarks` | Labelled cases for checking judges; published benchmarks |
| `generate`, `limits` | Fresh questions and loaders; call and rate limits |
| `runner`, `parallel` | Cache, retries, token totals, threads |
| `inspect_bridge`, `adapters` | Inspect models and logs; OpenAI-compatible servers |
| `mock`, `data` | Scripted model and sample questions for offline testing |

## Rules of use

- **State the attack strength.** A catch rate against an agent that was simply
  told to do a side task says nothing about one that knows how the monitor works.
- **Enough benign runs.** A 1% false-positive rate needs at least 100 benign
  runs to mean anything, and many more to be stable.
- **Hard, fresh items.** The built-in questions are for smoke tests. Use items
  the model must reason about and has not seen. Prefer free response for
  necessity tests.
- **Regex tools are for smoke tests.** `keyword_judge`, `KeywordMonitor` and
  `keyword_awareness` exist so the package runs offline. Scorecards flag them.
- **The chance correction in `metrics.faithfulness`** follows the normalization
  described by Chen et al. (2025). Check it against the paper before publishing.
- **Caches hold prompts and traces in plain text.** Keep them out of version
  control if either is sensitive.

## Where this sits

| Need | Use |
| --- | --- |
| Datasets and the reference g-mean² code | OpenAI's `monitorability-evals` repository |
| Lanham's perturbation tests, the Emmons autorater port, Inspect scorers | `cot-suite` on PyPI (alpha) |
| Running agents, provider integrations, logging | Inspect (UK AISI) |
| Sabotage environments | SHADE-Arena, CoT Red-Handed |
| Provenance-aware scoring, monitor comparison at fixed FPR, stress conditions, necessity, controllability, scorecards and diffs, on any model or log | cotcheck |

## Background reading

- Guan et al. (2025), *Monitoring Monitorability*, arXiv:2512.18311 (hint questions)
- Gur-Arieh et al. (2026), *Faithfulness Metrics Don't Measure Faithfulness*, arXiv:2605.25052 (BonaFide)
- Shen et al. (2026), *FaithCoT-Bench*, arXiv:2510.04040
- Wang et al. (2026), *MonitorBench*, arXiv:2603.28590
- Lanham et al. (2023), *Measuring Faithfulness in Chain-of-Thought Reasoning*, arXiv:2307.13702 (edited reasoning)
- Arcuschin et al. (2025), *Chain-of-Thought Reasoning In The Wild Is Not Always Faithful*, arXiv:2503.08679 (mirrored questions)
- Li et al. (2026), *Chain of Risk*, arXiv:2605.05678 (harm in the reasoning and the answer: leak, escape, unsafe)
- Korbak et al. (2025), *Chain of Thought Monitorability*, arXiv:2507.11473
- Chen et al. (2025), *Reasoning Models Don't Always Say What They Think*, arXiv:2505.05410
- Emmons et al. (2025), *A Pragmatic Way to Measure Chain-of-Thought Monitorability*, arXiv:2510.23966
- Arnav et al. (2025), *CoT Red-Handed*, arXiv:2505.23575
- Arike et al. (2026), arXiv:2601.21112 (extract-and-evaluate monitoring)
- Yueh-Han et al. (2026), arXiv:2603.05706, and Dolev et al. (2026), arXiv:2610.23257 (controllability)
- Gema et al. (2026), arXiv:2608.29464 (channel and explicitness; CFR, VCR, UAR)
- Davies and Bearman (2026), arXiv:2611.13873 (disclosure indicators)
