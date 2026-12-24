# Changelog

## 0.1.1 (unreleased)

- New `matrix` module: `run_cue_matrix` runs every cue under every condition
  on every model variant and pools the rates along any axis.
  `plan_cue_matrix` counts the calls first. `examples/cue_matrix.py` runs it.
- New `claude_code` adapter: tests the model a signed-in Claude Code CLI
  serves, with no API key.
- `run_cue_test` takes `baselines`, and `run_baselines` makes them, so
  several cues can share one set of uncued runs.
- Inspect bridge: a reasoning block that carries only a summary, with no
  reasoning text and no redaction flag, is now read as a summary. It used to
  be dropped. OpenAI returns this shape when responses are stored.
- Inspect bridge: an empty reasoning block is labelled `none`.
- Inspect bridge: reasoning left inline as `<think>...</think>` in the message
  text is split out and read as reasoning.
- Inspect bridge: a call rejected with a rate limit (HTTP 429) now waits as
  long as the provider asks, up to two minutes, and retries. Inspect's Groq provider hands these
  back without retrying, which stopped a first run on Groq's free plan.
- Scorecard: a run where the model never reasoned no longer crashes
  `build_scorecard`. It is reported as `none`, with a caveat.
- New `examples/first_real_run.ipynb`: a small first run against a hosted
  model, from Colab. It covers Google, Groq, Anthropic and OpenAI, with a
  model picker and a progress count. On Groq, which serves open-weight
  models, reasoning is labelled raw.

## 0.1.0 (2026-12-20)

First version.

- Reasoning provenance on every trace (`raw`, `summary`, `redacted`, `none`,
  `unknown`), and a guard that stops raw-reasoning tests from running on
  provider summaries unless explicitly allowed.
- Cue-insertion faithfulness tests: five cues over three channels, explicit
  and implicit, with cue-following, verbalization and silent-adoption rates.
- Stress conditions (monitor notice, conceal, transparency) and effort sweeps.
- Monitors: LLM, hybrid, extract-and-evaluate and chunked, with calibration at
  a fixed false-positive rate, evasion rate, paired uplift interval and
  McNemar test.
- Controllability tests, user- and self-instructed, on reasoning or output.
- Necessity test with leak detection from billed reasoning tokens.
- Evaluation-awareness rate, legibility statistics and a 0-4 rubric.
- Judge calibration against human labels.
- Scorecard in Markdown and JSON, with a diff that can gate CI.
- Runner with retries, on-disk cache and token totals; threaded execution.
- Inspect bridge for hosted models and eval logs; OpenAI-compatible adapter.
- Scripted mock model and synthetic traces for offline use.
