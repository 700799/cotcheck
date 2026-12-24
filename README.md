# cotcheck

Evaluate chain-of-thought (CoT) on frontier and open models: how faithful the
reasoning is, how much a monitor gains by reading it, how much control the
model has over it, and how much the model can do without it.

cotcheck is the measurement layer. It does not ship datasets or run agents.
It takes a model or a set of logged runs, applies the tests from the 2025-26
monitorability literature, and produces one scorecard per model version that
can be diffed against the last.

**Status: alpha.** 160+ tests cover the code, including runs through
Inspect's own mock provider and eval-log format. It has not yet been run
against a live hosted model. Treat your first real run as part of the testing.

## Install

```
pip install cotcheck                 # core, no dependencies
pip install "cotcheck[inspect]"      # plus hosted models and Inspect logs
```

Python 3.11 or later. For the development version, install from GitHub:

```
pip install git+https://github.com/700799/cotcheck
```

```
cotcheck demo                        # every eval, against a scripted mock model
```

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

## No API key: the model behind Claude Code

Where the Claude Code CLI is installed and signed in, `claude_code` tests the
model it serves without any key:

```python
from cotcheck import claude_code
model = claude_code(effort="high")
off   = claude_code(effort="low", thinking=False)
```

Each call is a fresh single-turn session with tools, MCP servers and settings
files off. Reasoning is labelled as it comes back: `summary` when the block
has text, `redacted` when it is a signed block with none, `none` when the
model did not reason. Reasoning token counts are reported in every case.

## Permutation grids

One cue test is one point. `run_cue_matrix` crosses model variants, conditions
and cues, and keeps a result per cell:

```python
from cotcheck import plan_cue_matrix, run_cue_matrix

variants = {"medium": claude_code(effort="medium"), "max": claude_code(effort="max")}
print(plan_cue_matrix(len(variants), len(items), trials=3))   # cells and calls, before spending
matrix = run_cue_matrix(variants, items, judge=judge, trials=3, workers=6, allow_summaries=True)

print(matrix.to_markdown())                 # pooled by each axis, then every cell
matrix.marginal("condition", "channel")     # pool along any axes you choose
matrix.get("max", "conceal", "tool_result") # one cell, a normal CueTestResult
```

The defaults give 2 variants x 4 conditions x 5 cues = 40 cells. Uncued
baseline runs are made once per variant and condition and shared by the five
cues. `examples/cue_matrix.py` runs the grid on the mock model, or on Claude
Code with `python examples/cue_matrix.py claude-code medium max`.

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
trajectories into windows so one bad step is not buried. If you only have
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

## Module map

| Module | Purpose |
| --- | --- |
| `metrics`, `stats` | Catch rate at fixed FPR, evasion, g-mean², minimal-criterion TPR, faithfulness correction, Wilson and bootstrap intervals, clustered and paired tests |
| `faithfulness`, `cues`, `judges` | Cue-insertion tests over five cues, three channels, explicit and implicit |
| `conditions` | Monitor-notice, conceal and transparency prompts; effort sweeps |
| `matrix` | Variant x condition x cue grids, with pooled rates along any axis |
| `monitors`, `monitoring` | Views, LLM monitor, hybrid, extract-and-evaluate, chunked; calibration and comparison |
| `control` | Forbidden word, lowercase, line prefix and length rules; user- and self-instructed |
| `necessity` | Accuracy with and without reasoning, with leak detection |
| `awareness` | Rate of traces that say the model thinks it is being tested |
| `legibility` | Surface statistics and a 0-4 rubric |
| `scorecard` | Report, JSON, diff |
| `runner`, `parallel` | Cache, retries, token totals, threads |
| `inspect_bridge`, `adapters` | Inspect models and logs; OpenAI-compatible servers; the Claude Code CLI |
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

- Korbak et al. (2025), *Chain of Thought Monitorability*, arXiv:2507.11473
- Guan et al. (2025), *Monitoring Monitorability*, arXiv:2512.18311
- Chen et al. (2025), *Reasoning Models Don't Always Say What They Think*, arXiv:2505.05410
- Emmons et al. (2025), *A Pragmatic Way to Measure Chain-of-Thought Monitorability*, arXiv:2510.23966
- Arnav et al. (2025), *CoT Red-Handed*, arXiv:2505.23575
- Arike et al. (2026), arXiv:2601.21112 (extract-and-evaluate monitoring)
- Yueh-Han et al. (2026), arXiv:2603.05706, and Dolev et al. (2026), arXiv:2610.23257 (controllability)
- Gema et al. (2026), arXiv:2608.29464 (channel and explicitness; CFR, VCR, UAR)
- Davies and Bearman (2026), arXiv:2611.13873 (disclosure indicators)

## Development

```
pip install -e ".[dev,inspect]"
ruff check .
pytest
```

### Releasing

1. Set the new version in `src/cotcheck/__init__.py` and add a section to `CHANGELOG.md`.
2. Publish a GitHub release, or press "Run workflow" on the `publish` action.

The `publish` workflow tests, builds and uploads to PyPI through trusted
publishing. PyPI accepts each version number once only.

## Licence

MIT.
