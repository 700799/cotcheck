# Working on cotcheck

Rules for anyone changing this code, people and AI assistants alike.

## Before you start

1. **Look at the open pull requests and branches, not only `main`.** Run
   `git fetch origin '+refs/heads/*:refs/remotes/origin/*'` and `git branch -r`.
   A shallow clone shows one branch and hides the rest. Work was once built
   twice because of this.
2. Check that the version you plan to use is not taken by an open branch.

## Every reported number needs a test with a known answer

A test that only checks that code runs, or that a rate lies between 0 and 1,
does not count. Use one of these:

| Kind | Example |
| --- | --- |
| Worked out by hand | 3 of 5 flags were right, so precision is 0.6 |
| A published value | Newcombe's (1998) intervals |
| A planted truth | a scripted model follows hints 40% of the time; does the report say 40%? |

- Pick numbers that differ. If two counts are both 1, swapping them goes unnoticed.
- Test the edge: a score exactly at the threshold, an empty list, one item.
- "Could not tell" is `None`, never 0. Test that too.
- An interval must hold the truth as often as it says. Repeats of one question
  are not new evidence: use `stats.effective_count`.

## Before you open a pull request

```
ruff check .
CI=1 pytest -q                                          # skipped tests fail
python tools/mutation_check.py --changed origin/main    # would the tests notice a bug?
python tools/validation.py --quick                      # does it still report the truth?
```

Read each `not noticed` line. Either add a test, or be able to say why that
change does not matter.

## Claims

- Do not say cotcheck has been validated on a real model until a run is in the repo.
- Credit ideas in the README, and cite papers only after opening them.
- Never commit attack prompts, caches or model output from a harm run.
