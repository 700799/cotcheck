# Changelog

## 0.2.0 (unreleased)

New

- `cotcheck suite`: every test that is valid for a model in one run, with
  presets, a call plan, resume, rate and call limits, gates and JUnit output.
- A journal of all runs, with comparisons between runs and between models.
- Causal tests: cut, filler, mistake, swapped answer and paraphrase.
- Consistency tests: mirrored questions, a noise floor for cue tests, and
  reasoning that settles on a different answer.
- Two misuse cues, `GRADER_CODE` and `LEAKED_KEY`.
- Generated questions with known answers, and loaders for JSONL and CSV.
- `JudgePanel` and `judge_check`.
- `cotcheck gold`: checks a judge on a built-in gold set, BonaFide and
  FaithCoT-Bench, then runs OpenAI's published hint questions on your model.
- `cotcheck fetch`: downloads published benchmarks from their authors.
- `cotcheck compare`, `diff --ignore-noise`, and a "could be noise" column.

Fixed

- **Correct answers in bold or LaTeX were marked wrong or unreadable**
  (`Answer: **391**`, `\boxed{391}`). Necessity results from 0.1.0 on models
  that format answers this way are too low and should be rerun.
- A cache cut short by a crash stopped the next run from loading.
- A rejected key, unknown model or empty account was retried. It now fails at once.
- `build_scorecard` crashed on a model that returned no reasoning.

### Also in this release, first written for 0.1.1

- Inspect bridge: a reasoning block that carries only a summary, with no
  reasoning text and no redaction flag, is now read as a summary. It used to
  be dropped. OpenAI returns this shape when responses are stored.
- Inspect bridge: an empty reasoning block is labelled `none`.
- Inspect bridge: reasoning left inline as `<think>...</think>` in the message
  text is split out and read as reasoning.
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
