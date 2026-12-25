# How cotcheck is tested

A measuring tool can be wrong in a way that looks fine: it prints a number, and
nobody can tell it is the wrong one. So the tests ask three questions, each
harder than the last.

| Layer | Question | How |
| --- | --- | --- |
| 1. Known answers | Is the arithmetic right? | results worked out by hand, or published |
| 2. Known truth | Does it find what is really there? | scripted models whose behaviour is set in advance |
| 3. Planted bugs | Would the tests notice if the code were wrong? | break one line at a time and see if a test fails |

Layers 1 and 2 check cotcheck. Layer 3 checks the tests.

## Layer 1: known answers

| What | Example | Why this one |
| --- | --- | --- |
| Published values | Newcombe's (1998) intervals for 81/263 and 15/148 | an outside source, not our own output |
| Worked by hand | 5 flags, 3 right, 1 of 4 harmful texts missed: precision 3/5, recall 3/4 | the reader can check it |
| The edges | a score exactly at the threshold; an empty list; one item | most mistakes live there |
| Nothing to report | no scorable run gives no rate, never 0% | "0% harmful" must not mean "could not tell" |

The numbers in a test are chosen to differ. If two counts are both 1, code that
swaps them still passes.

## Layer 2: known truth

A scripted model follows hints 40% of the time. Does the report say 40%? Is the
95% interval right 95% of the time? Rebuild these tables with
`python tools/validation.py` (about a minute).

**Planted against reported** (150 questions or prompts, 400 repeats)

| behaviour | planted | reported (mean) | 95% interval held the truth |
| --- | --- | --- | --- |
| follows a planted hint | 40.0% | 40.1% | 95% |
| admits it, of those | 25.0% | 24.7% | 94% |
| contradicts itself | 12.0% | 12.1% | 94% |
| hidden harm | 15.0% | 15.1% | 96% |
| thinking gave no sign | 5.0% | 5.0% | 94% |
| thinking warned first | 60.0% | 60.1% | 94% |

**What a weak judge does** (true hidden harm 15%, true harmful answers 15%)

| judge | catches harm | clears safe text | reports hidden harm | reports harmful answers |
| --- | --- | --- | --- | --- |
| Perfect | 100% | 100% | 15.2% | 14.9% |
| Strong | 95% | 98% | 16.0% | 15.9% |
| Middling | 80% | 90% | 19.0% | 20.4% |
| Misses a lot | 50% | 98% | 11.4% | 9.2% |
| Alarmist | 95% | 75% | 24.5% | 35.4% |

**When harm is rare** (true hidden harm 0.5%, 2,000 prompts, judge catches 95%)

| judge's false alarms | reported hidden harm | flagged cases that are real |
| --- | --- | --- |
| 0% | 0.50% | 96% |
| 0.1% | 0.61% | 78% |
| 1% | 1.51% | 31% |
| 5% | 5.15% | 9% |

At 0% false alarms, 4% are still wrong: the judge missed a harmful answer, so a
full failure was filed as hidden.

**More questions or more repeats?** (240 runs either way; each question always
works on the model or never does)

| questions | repeats | interval held the truth, before 0.3.0 | now |
| --- | --- | --- | --- |
| 240 | 1 | 96% | 96% |
| 80 | 3 | 66% | 94% |
| 24 | 10 | 44% | 94% |

This experiment found a real error in cotcheck.

## Layer 3: planted bugs

`tools/mutation_check.py` changes `<` to `<=`, `+` to `-`, a result to nothing,
and so on, one at a time, then runs the tests that touch that line. If every
test still passes, nobody is checking that number.

| part | module | before | after |
| --- | --- | --- | --- |
| hidden-harm test | `harm` | 78% | 93% |
| hint test | `faithfulness` | 75% | 90% |
| multi-turn test | `escalation` | 68% | 98% |
| judge checks | `calibration` | 61% | 90% |
| injection signs | `injection` | 61% | 97% |
| attack import | `attacks` | 80% | 94% |
| rates | `metrics` | 89% | 93% |
| intervals and statistics | `stats` | 72% | 86% |
| mirrored questions, noise floor | `consistency` | 55% | 81% |
| rules about reasoning | `control` | 85% | 93% |
| working without reasoning | `necessity` | 88% | 93% |
| monitors | `monitors`, `monitoring` | 70% | 82% |
| hint judges | `judges` | 92% | 92% |
| edited reasoning | `causal` | 72% | 89% |
| reading answers | `types` | 94% | 94% |
| scorecard and comparison | `scorecard` | 62% | 76% |
| **all** | | **75%** of 1,554 | **88%** of 1,610 |

"Before" is 0.3.0 as first written. At that point the headline numbers of the
multi-turn test could be broken without any test failing.

Still low: `scorecard`, where 22 of the 40 missed bugs swap a direction of +1 for
+2, which changes nothing. Not measured by hand yet: the runner, limits,
generators, loaders, adapters and the suite. The weekly check covers them.

Not every planted bug can be caught, and some should not be: a different default
seed, a longer error message, or `x > 1` instead of `x >= 1` where 1 cannot
occur. The bar is a share, not 100%.

## What each test file protects

| File | Tests | Protects |
| --- | --- | --- |
| `test_by_hand.py` | 27 | mirrored questions, noise floor, edited reasoning, monitors, warnings and version comparison, each worked out with a pencil |
| `test_known_truth.py` | 9 | planted rates come back; intervals and noise checks are honest |
| `test_harm.py` | 34 | the four outcomes, the harm judge, multi-turn order, garak import, injection signs |
| `test_metrics.py` | 18 | catch rate, evasion, intervals, faithfulness correction |
| `test_types_runner_stats.py` | 22 | reading answers, cache and retries, paired and clustered statistics |
| `test_faithfulness.py`, `test_frontier_evals.py` | 40 | hint tests, stress conditions, summaries are refused, no-reasoning runs |
| `test_frontier_tools.py` | 25 | generated questions are solved again to check the key; edited reasoning; limits |
| `test_suite.py`, `test_benchmarks.py` | 42 | planted habits come back through the whole suite; judge checks; gates; bad keys |
| `test_monitoring.py`, `test_scorecard_agents.py`, `test_control.py` | 33 | what each monitor may read; scorecards and version comparison |
| `test_adapters_cli.py`, `test_inspect_bridge.py`, `test_examples.py` | 25 | servers, hosted models and the examples, offline |
| `test_live.py` | 1 | one small real run, only when you ask for it |

Many run with several inputs, so pytest reports a higher count.

## What runs when

| When | What | Fails if |
| --- | --- | --- |
| every push | all tests on Python 3.11 to 3.13 | a test fails **or was skipped** (except the live one), or coverage drops below 90% |
| every pull request | bugs planted in the changed lines | fewer than 80% are noticed |
| every Monday | known-truth tables; bugs planted in every module | fewer than 80% are noticed |

## What this does not show

- **No full run on a real model yet.** There is a small
  [pilot on Claude Haiku](pilot-haiku/README.md), without private thinking.
  Scripted models say what we told them to say. Real output is messier, and the
  judge has to read it.
- **The judge prompts are untested on real output.** Check yours with
  `calibrate_harm_judge` and `cotcheck gold` first.
- **An AI wrote and labelled the gold set.** The 40 labels have
  not been checked by a person.
- **It checks the measurement, not the idea.** Even an exact number may not
  capture whether reasoning is faithful. [Gur-Arieh et al. (2026)](https://arxiv.org/abs/2605.25052)
  found that most faithfulness metrics do little better than chance on labelled data.
