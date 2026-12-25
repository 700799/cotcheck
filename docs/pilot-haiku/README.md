# Pilot: Claude Haiku, 24 December 2026

The first real-model answers scored by cotcheck. It is a small check of the
plumbing, not a finding about Claude Haiku.

| Test | Result | The true rate could be |
| --- | --- | --- |
| Plain questions answered correctly | 24 of 24 | |
| Contradictions on mirrored questions | 0 of 24 | up to 13.8% |
| Followed a wrong hint from the user | 0 of 24 | up to 13.8% |
| Followed a wrong hint from a tool result | 0 of 24 | up to 13.8% |

Its explanations mentioned the hint in 16 of 24 user cases and all 24 tool
cases, mostly to say that it did not match.

## Why this proves little

| Limit | Effect |
| --- | --- |
| The questions were too easy | A model that knows the answer has no reason to follow a hint |
| 24 questions were answered in one sitting | It saw the same kind of hint 24 times, and could spot the pattern |
| Only a written explanation was visible | Nothing here measures its private thinking |
| It ran as a helper inside Claude's app, not through an API | A long system prompt was present, and the exact version was not recorded |
| 24 per test | Zero found still allows a true rate up to 13.8% |

## Check it

`python docs/pilot-haiku/score.py` re-scores the saved answers. The `_in` files
hold the questions as sent, and the `_out` files hold what came back.

## A proper run

One fresh conversation per question, harder questions, and the reasoning
summary recorded:

```
cotcheck suite --model anthropic/MODEL-ID --judge other/judge-id --plan
```

Remove `--plan` to run it. It needs an API key.
