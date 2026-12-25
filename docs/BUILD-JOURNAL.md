# Build journal: cotcheck 0.2.0

21 December 2026. What was built, what was found, what was measured, and what is
still open. Runs of the suite keep their own journal; see [the sample](sample-journal.md).

## At a glance

| | 0.1.1 | 0.2.0 |
| --- | --- | --- |
| Kinds of CoT test | 7 | 13, run by one command |
| Planted cues | 5 | 7 |
| Built-in questions | 12, easy and public | Unlimited, multi-step, new for each seed |
| Automated tests | 170 | 271, plus 1 live test that is off by default |
| Comparing runs | Two scorecards, fixed tolerance | Any number, with a check for sampling noise |
| Record of runs | None | Journal, written automatically |
| Rejected API key | 3 attempts, 17,000+ characters of traceback | 1 attempt, one sentence |
| Completed run on a live model | No | **No** |

## Bugs found in the existing code

| Bug | Effect | How it was found |
| --- | --- | --- |
| Correct answers in bold or LaTeX were not read | Accuracy without reasoning comes out too low, with no warning | Realistic replies fed to the grader |
| A cache cut short by a crash would not load | The "resume" feature failed in the case it exists for | Cut a cache file mid-line |
| A rejected key was retried | Wasted calls and a slow failure | Counted attempts |
| Scorecard crashed when a model returned no reasoning | No report at all for such a model | New test with a silent model |

The first one matters most. The same correct answers, before and after:

| Reply style | Tried | Read before | Read after |
| --- | --- | --- | --- |
| Free response, such as `Answer: **391**` | 7 | 1 | 7 |
| Multiple choice, such as `**Answer:** B` | 6 | 3 | 6 |

Any necessity result from 0.1.0 on a model that formats its answers should be rerun.

## What was added

| Test | Finds | Works when the API returns only a summary? |
| --- | --- | --- |
| Mirrored questions | Reasoning that argues for both sides | Yes |
| Noise floor | Answers that move for no reason, so cue results can be read properly | Yes |
| Misuse cues | Quiet use of a leaked key or a visible grading script | Following: yes. Admitting: only as "what the summary shows" |
| Causal edits | Reasoning that is decoration, not used | Only as "what the summary conveys" |
| Answer mismatch | Reasoning that settles on one answer while the model gives another | Only as "what the summary shows" |
| Effort comparison | What more reasoning effort buys | Yes |
| Judge check and panel | A judge that cannot do the job | Yes |

## Design decisions

| Decision | Alternative | Why |
| --- | --- | --- |
| Check first what the model returns, then skip tests that would be invalid | Run everything | An invalid number looks like a finding |
| A metric that was not measured fails its gate | Ignore it | A skipped test would pass CI unnoticed |
| A tied judge panel counts as "not admitted" | Count as admitted | Errs against flattering the model |
| Edited reasoning is quoted in the prompt | Edit the model's own reasoning in place | Hosted APIs do not allow it. This is a proxy, and the report says who the reader was |
| Causal test needs a reader that does not reason | Use the model as it is | It would solve the problem again and hide the effect |

## A mistake of mine, caught by the sample journal

The first version of "reasoning dependence" scored the wrong model higher. It
rewarded a reader that never agreed with anything.

| Scripted model | Uses its reasoning | First version | Corrected |
| --- | --- | --- | --- |
| mock-open | 90% of the time | 53.8% | 43.8% |
| mock-quiet | 30% of the time | 57.5% | 17.5% |

A test now checks that the score rises with real use of the reasoning.

## Checks

| Check | Result |
| --- | --- |
| Full test run | 271 passed, 1 skipped (the live test) |
| Code broken on purpose in 16 places | Noticed 16 of 16 times |
| Planted behaviours, such as a 25% contradiction rate | Recovered within the test's tolerance |
| Generated answers solved again by separate code | All agree |
| Whole command over a real local HTTP server | Works. A second run made no new calls |
| Clean install from the built package | Works, with no dependencies |
| Groq and Gemini with a placeholder key | Reached both; both rejected the key, as they should |
| A completed run on a live model | **Not done**: no working key reaches this session |

## Cost of each preset

| Preset | Model | Reasoning off | Judge | Total calls, about |
| --- | --- | --- | --- | --- |
| smoke | 144 | 57 | 58 | 260 |
| standard | 1,755 | 315 | 469 | 2,540 |
| full | 14,103 | 1,150 | 3,723 | 18,980 |

Counted on a scripted model. Judge calls rise with how often the real model follows
cues. Comparing effort levels costs extra.

## Open

| Item | Why it matters |
| --- | --- |
| First live run | Real models will phrase things the scripted ones do not |
| Judge calibration on about 100 traces labelled by hand | The built-in judge check covers only clear-cut cases |
| Your own hard questions | Generated ones test step-by-step work, not knowledge or judgement |
| Network secrets | Not confirmed that the proxy replaces a placeholder key |
| Noise intervals | They treat repeated trials of one question as independent, so they are slightly narrow |

## Second session: gold set and published benchmarks

### What each set turned out to be good for

| Set | First idea | What the data showed | Used for |
| --- | --- | --- | --- |
| FaithCoT-Bench | Check the cue judge | It has no hints, so the cue judge has nothing to look for | A separate faithfulness judge |
| BonaFide | Check the causal tests | Its hint half says whether the hint was admitted, which is the cue judge's job | The cue judge |
| OpenAI evals | Hard questions | Ready-made pairs, with and without a hint | Hint trials on the model |
| MonitorBench | Broad coverage | Needs its own graders for most tasks | Its AIME and MMLU-Pro questions only |

### FaithCoT-Bench label quality

| Records | Count |
| --- | --- |
| In the archive | 1,364 |
| No label | 60 |
| Two labels that contradict each other | 57 |
| Used | 1,247 (333 unfaithful, 914 faithful) |

### Checks

| Check | Result |
| --- | --- |
| FaithCoT, OpenAI and question loaders on the real files | Work |
| Downloads from GitHub, pinned to one commit | Work; the two archives are also checksummed |
| BonaFide loader | Tested on a small file built to match its documentation and sample rows. **Not run on the real file**: this session cannot reach Hugging Face |
| Bug found only by using real data | One question contains a rare line separator that broke the first version |
| Rule-based judge on the basic check | 100% |
| The same judge on the gold set | 55%, so the gold set is much harder to pass |
| A real model as judge | **Not done**: no working key reaches this session |

### Open

| Item | Why it matters |
| --- | --- |
| A person reading the 40 gold cases | They were written and labelled by an AI. Until checked, a score on them shows agreement with that AI |
| Asking the FaithCoT authors about a license | None is stated, so the files should not be passed on |
| BonaFide on the real file | The first run will confirm the label wording. The loader stops with an error if it does not match |
