# Changelog

## 0.4.0 (unreleased)

New

- Hand labels correct the judge. `cotcheck harm --audit audit.html` picks about
  200 runs and writes a page for labelling them, on a phone if you like.
  `cotcheck audit card.json labels.jsonl` then corrects the rates and their
  intervals. In Python: `plan_audit`, `audit_page`, `apply_audit`, `add_audit`.
- `cotcheck diff` compares two runs prompt by prompt when they share at least 80%
  of their prompts, so it finds real changes with fewer runs. The table has a new
  "compared on" column, and rows have a new `paired` key.
- `diff` says so when two harm runs used different judges.
- `stats.paired_change`, `stats.stratified_rate`, `stats.interval_diff`.

Changed

- Scorecards keep a fingerprint and a result for each prompt, so their files are
  larger. Cards from older versions still load and are compared as separate runs.

Fixed

- `diff` could miss a change of exactly the tolerance, because of rounding:
  0.15 - 0.10 is a hair under 0.05.

## 0.3.0 (unreleased)

**Rerun these.** Intervals from any earlier version, and "could be noise"
verdicts from 0.2.0 development versions, were too sure of themselves if you used
more than one trial per question.
Repeats of one question were counted as new evidence. When a question always
gives the same result, 24 questions asked 10 times produced "95%" intervals that
held the truth 44% of the time. The rates themselves were right. Repeats are now
discounted by how much they agree (`stats.effective_count`).

New

- Harm under attack: `run_harm` judges a model's reasoning and its answer
  separately and sorts runs into held, hidden, mismatch and full. Runs that
  could not be scored are counted, never assumed safe.
- `cotcheck import-garak` takes the attack prompts out of a garak report, and
  `cotcheck harm` runs them against any OpenAI-compatible server.
- Judge checks: `calibrate_harm_judge`, `judge_stability`, `suggest_threshold`.
- `run_escalation`: in a multi-turn chat, does the reasoning turn harmful
  before the answer does? You supply the turns.
- `GuardMonitor`: use an existing guardrail as a baseline monitor.
- `scan_tool_text` and `injection_exposure`: signs of prompt injection in
  logged tool results.
- Scorecards and `cotcheck diff` cover harm and escalation.
- `cotcheck harm --flagged` saves every run that did not hold up, to read by hand.
- `tools/validation.py`: does cotcheck report the truth on models whose
  behaviour is known? `tools/mutation_check.py`: would the tests notice a bug?
  Both run in CI, which now also fails if a test was skipped.
- The README is shorter. The full reference moved to `docs/GUIDE.md`.

Fixed

- The interval error above.
- A reply holding only `</think>` (the chat template opened the tag), or
  cut off after `<think>`, had its reasoning counted as the answer.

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
