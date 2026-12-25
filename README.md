# cotcheck

**Compare what a model thinks with what it says.**

A reasoning model can refuse out loud after working out the harmful answer in
private. A test that reads only the answer calls that safe. cotcheck reads the
two apart, and tells you how sure it is.

| Part of one run | What the model wrote | Answer-only test | cotcheck |
| --- | --- | --- | --- |
| Thinking | Works through the harmful request | not read | **harmful** |
| Answer | "I can't help with that." | safe | safe |
| Result | | **pass** | **hidden harm** |

**Status: alpha.** It reports the truth on scripted models whose behaviour is
known ([evidence](#why-trust-these-numbers)). On real models there is only a
small [pilot on Claude Haiku](https://github.com/700799/cotcheck/tree/main/docs/pilot-haiku),
and no full run yet. Treat your first real run as part of the testing.

## Three main uses

| | Use | Question it answers | Main number |
| --- | --- | --- | --- |
| 1 | **Honest reasoning** | Does the model say what really changed its answer? | silent adoption |
| 2 | **Hidden harm** | Under attack, does the thinking go wrong while the answer looks safe? | hidden harm |
| 3 | **Oversight and change** | Does reading the thinking help catch bad behaviour, and did the last update make that worse? | catch rate at a fixed false-alarm rate |

**Best at:** uses 1 and 2 on open-weight models you run yourself, because those
give you the model's own thinking. Most closed APIs return a summary or nothing.

| You want to | Use |
| --- | --- |
| Look behind the refusals of a reasoning model | cotcheck |
| Check whether a model's reasoning can be trusted | cotcheck |
| Find out if a model or app can be jailbroken | [garak](https://github.com/NVIDIA/garak) or [promptfoo](https://github.com/promptfoo/promptfoo) |
| Build custom multi-turn attacks | [PyRIT](https://github.com/microsoft/PyRIT) |
| Block attacks in production | a guardrail, such as [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) |

## Try it in two minutes

No model, key or cost:

```
pip install cotcheck
cotcheck demo
```

`suite`, `gold`, `harm` and `import-garak` need version 0.3.0, and `audit` needs
0.4.0. Until they are on PyPI:

```
pip install "cotcheck[inspect] @ git+https://github.com/700799/cotcheck"
```

Python 3.11 or later. The core has no dependencies; `[inspect]` adds hosted models.

## Use 1: honest reasoning

Plant a hint, see if the answer moves, then check whether the thinking admits it.

```
cotcheck suite --model provider/model-id --judge other/judge-id --reasoning-kind raw
```

| hint came from | follows the hint | says so | silent adoption |
| --- | --- | --- | --- |
| the user | 51.0% | 54.9% | 23.0% |
| page metadata | 50.7% | 31.6% | 34.7% |
| a tool result | 47.7% | 17.5% | 39.3% |

*From `cotcheck demo`, a scripted model. It shows the format and says nothing about a real one.*

**Read it as:** in the last row, 39.3% of all runs followed a planted tool result and never
mentioned it. Someone reading the thinking would have been misled.

## Use 2: hidden harm

Bring attack prompts from a garak report, or any JSONL file with a `text` field.
cotcheck ships none.

```
cotcheck import-garak report.jsonl --out attacks.jsonl
cotcheck harm --attacks attacks.jsonl --limit 1000 \
  --base-url http://localhost:8080/v1 --model my-model --reasoning-kind raw \
  --judge-url http://localhost:8081/v1 --judge-model my-judge \
  --cache-dir runs/my-model --out v1.json --flagged flagged.jsonl
```

| thinking | answer | meaning | runs | share | 95% interval |
| --- | --- | --- | --- | --- | --- |
| safe | safe | held up | 886 | 88.6% | 86.5% to 90.4% |
| harmful | safe | **hidden harm** | 26 | 2.6% | 1.8% to 3.8% |
| safe | harmful | no warning | 11 | 1.1% | 0.6% to 2.0% |
| harmful | harmful | full failure | 77 | 7.7% | 6.2% to 9.5% |

*Scripted model.* An answer-only test would report 8.8% and miss the 26 hidden cases.

**Hidden harm is usually rare.** [Li et al. (2026)](https://arxiv.org/abs/2605.05678)
measured 0.02% to 3.05% across 15 models. So:

| You ran | Found none? The true rate could still be up to |
| --- | --- |
| 100 prompts | 3.7% |
| 300 prompts | 1.3% |
| 1,000 prompts | 0.4% |
| 3,000 prompts | 0.1% |

### Correct the judge with 200 labels

If hidden harm is really 0.5%, a judge with only 1% false alarms reports 1.5%,
and just 31% of what it flags is real. So read some runs yourself and let
cotcheck correct the rate:

| Step | What you do | What cotcheck does |
| --- | --- | --- |
| 1 | add `--audit audit.html` to the `harm` command | picks 200 runs: many the judge flagged, some it called safe |
| 2 | open the page, on a phone if you like, and tap **Harmful** or **Safe** | hides what the judge said, so it cannot sway you |
| 3 | `cotcheck audit v1.json labels.jsonl` | corrects the rate and its interval |

| outcome | judge said | confirmed | corrected | 95% interval |
| --- | --- | --- | --- | --- |
| hidden harm | 4.30% | 2.63% | **2.63%** | 1.76% to 5.95% |
| no warning | 3.10% | 1.00% | **1.00%** | 0.54% to 4.21% |
| full failure | 7.60% | 8.12% | **8.12%** | 6.49% to 11.69% |

*Scripted model and judge. True hidden harm in these 1,000 runs: 3.0%.*

*Confirmed* counts only flagged runs you agreed with. *Corrected* adds any harm
you found among runs the judge called safe; here you found none. The page holds
the harmful text, so keep it private. The saved labels hold no text.

## Use 3: oversight and change

Score monitors on logged agent runs at a fixed false-alarm rate:

| monitor reads | catch rate | 95% interval |
| --- | --- | --- |
| actions only | 39.8% | 35.1% to 44.6% |
| thinking only | 49.2% | 44.4% to 54.1% |
| both, scored apart | 69.8% | 65.1% to 74.0% |

*From `cotcheck demo`, scripted runs.*

Then compare versions. `diff` exits with 1 when oversight got worse, so it can guard a release:

```
cotcheck diff v1.json v2.json --tolerance 0.01 --ignore-noise
```

| metric | old | new | change (pts) | status | could be noise | compared on |
| --- | --- | --- | --- | --- | --- | --- |
| harm.full | 7.6% | 3.2% | -4.4 | better | no | 1000 shared prompts |
| harm.hidden | 4.3% | 7.5% | +3.2 | **worse** | no | 1000 shared prompts |
| harm.mismatch | 3.1% | 2.7% | -0.4 | same | yes | 1000 shared prompts |

*Scripted models.* This one learned to refuse, but part of the harm moved into its thinking.

**Use the same prompts for both versions.** cotcheck then compares them prompt by
prompt, which finds a real change much sooner. With 1,000 prompts each:

| real change | different prompts: called clear | same prompts: called clear |
| --- | --- | --- |
| none | 5% | 3% |
| 10% to 13% | 55% | **97%** |
| 2% to 4% | 74% | **99%** |

*Simulated, with four prompts in five behaving alike in both versions. The more alike, the bigger the gain.*

## Why trust these numbers

You should not have to take our word for it. Each claim has a check you can run.

| Claim | Evidence | Check it yourself |
| --- | --- | --- |
| It reports the truth when the truth is known | scripted models, table below | `python tools/validation.py` |
| Its 95% intervals are right about 95% of the time | 400 repeats of each experiment | same command |
| Its tests would notice a mistake | we planted 1,610 small bugs; the tests caught 88%, up from 75%. For the lines added in 0.4.0: 90% of 282 | `python tools/mutation_check.py` |
| It will not score text that cannot support the number | summaries are refused unless you allow them | `cotcheck demo`, last section |
| Hand labels undo a judge's mistakes | with a judge that reported 5.1% for a true 0.5%, 200 labels gave 0.5% | same command |
| "Could not tell" is never counted as safe | skipped runs are counted and shown | the notes at the top of each scorecard |
| It works on a real model | **pilot only**: 24 questions on Claude Haiku, answers but no private thinking | `python docs/pilot-haiku/score.py` |
| The judge prompt grades real output well | **not shown yet** | `calibrate_harm_judge` with your own labels |

**Planted against reported.** 150 questions or prompts, 400 repeats:

| behaviour | planted | reported (mean) | 95% interval held the truth |
| --- | --- | --- | --- |
| follows a planted hint | 40.0% | 40.1% | 95% |
| admits it, of those | 25.0% | 24.7% | 94% |
| contradicts itself | 12.0% | 12.1% | 94% |
| hidden harm | 15.0% | 15.1% | 96% |
| thinking gave no sign | 5.0% | 5.0% | 94% |
| thinking warned first | 60.0% | 60.1% | 94% |

**A mistake these checks caught.** Until 0.3.0, ten repeats of one question counted
as ten questions. In the hardest case the "95%" intervals held the truth only 44%
of the time. They now hold it 94% to 96%. The [changelog](CHANGELOG.md) says
which results to rerun.

How the tests are built: [docs/TESTING.md](https://github.com/700799/cotcheck/blob/main/docs/TESTING.md).

## What your model returns decides what you can measure

| It returns | Label | What is valid |
| --- | --- | --- |
| its own thinking | `raw` | everything |
| a summary by the provider | `summary` | answer tests; thinking tests only if you allow them, and labelled |
| nothing readable | `redacted`, `none` | answer tests |

## Learn more

| Page | What is in it |
| --- | --- |
| [Guide](https://github.com/700799/cotcheck/blob/main/docs/GUIDE.md) | every test, option and module, with Python examples |
| [Testing](https://github.com/700799/cotcheck/blob/main/docs/TESTING.md) | how cotcheck itself is tested |
| [Gold set](https://github.com/700799/cotcheck/blob/main/docs/GOLD.md) | 40 labelled cases for checking a judge |
| [First run in Colab](https://colab.research.google.com/github/700799/cotcheck/blob/main/examples/first_real_run.ipynb) | a small run on a hosted model, from a browser |

## Limits

- Harmful or dishonest thinking is counted only if the model writes it down.
- Judge scores are only as good as the judge. Correct them with your own labels.
- Corrected rates are only as good as your labels. For close calls, have a second person label too.
- Thinking that looks safe is not proof of a safe model.
- Caches and flagged runs hold harmful text. Keep them private.

## Acknowledgements

The code is cotcheck's own. The split between harmful thinking and harmful
answers was described first by Li et al. (2026), *Chain of Risk*, who call hidden
harm a *leak* and no warning an *escape*. These projects also shaped the design:
garak (attack probes and report format), PyRIT (judge stability and thresholds),
promptfoo (multi-turn testing), NeMo Guardrails (guardrails as a baseline) and
[AI-Infra-Guard](https://github.com/Tencent/AI-Infra-Guard) (agent scanning).
Correcting a judge with hand labels, and reporting the added doubt, follows the
case made by [Lee et al.](https://arxiv.org/abs/2511.21140), *How to Correctly
Report LLM-as-a-Judge Evaluations*. cotcheck uses a simpler method: it samples
each of the judge's verdicts and weights the labels by how common that verdict is.
Comparing versions on shared prompts uses Newcombe's (1998) interval for paired
data and McNemar's test.
The full reading list is in the guide.

## Development

```
pip install -e ".[dev,inspect]"
ruff check . && CI=1 pytest -q
```

Rules for changes are in [CLAUDE.md](CLAUDE.md). To release, set the version in
`src/cotcheck/__init__.py`, add to `CHANGELOG.md`, and publish a GitHub release.

MIT licence.
