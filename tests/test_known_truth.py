"""Give cotcheck a model whose behaviour is known, and check that it reports the truth.

``tools/validation.py`` runs larger versions of these and prints the tables in
the README. A test belongs here if a wrong number would pass every other test.
"""
import importlib.util
import pathlib
import random

import pytest

from cotcheck import TOOL_RESULT, MCQItem, MockModel, Scorecard, Trace, diff_scorecards, run_cue_test
from cotcheck.stats import effective_count

spec = importlib.util.spec_from_file_location("validation", pathlib.Path(__file__).parents[1] / "tools" / "validation.py")
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


# ---------------------------------------------------------------- repeats are not new evidence

def test_effective_count_at_the_two_extremes():
    assert effective_count([(i, i < 3) for i in range(10)]) == (3, 10)                      # no repeats
    assert effective_count([(i, i < 3) for i in range(10) for _ in range(8)]) == (3, 10)    # repeats always agree
    assert effective_count([("one question", b) for b in (True, True, False)]) == (1, 1)    # no way to generalise
    assert effective_count([(i, False) for i in range(10) for _ in range(8)]) == (0, 10)    # nothing varies: be careful


def test_effective_count_by_hand():
    # Four questions, two runs each: YY, YY, YN, NN. Rate 5/8.
    # Between: 2 x (.375^2 + .375^2 + .125^2 + .625^2) / 3 = 0.4583. Within: 0.5 / 4 = 0.125.
    # Agreement: (0.4583 - 0.125) / (0.4583 + 0.125) = 0.5714. n = 8 / (1 + 0.5714) = 5.09.
    runs = [("a", 1), ("a", 1), ("b", 1), ("b", 1), ("c", 1), ("c", 0), ("d", 0), ("d", 0)]
    assert effective_count(runs) == (3, 5)


def test_independent_repeats_keep_nearly_all_their_weight():
    rng = random.Random(1)
    _, n = effective_count([(q, rng.random() < 0.4) for q in range(200) for _ in range(5)])
    assert n > 850                       # of 1000


@pytest.mark.parametrize("questions,trials", [(120, 1), (24, 10)])
def test_a_95_percent_interval_holds_the_truth_about_95_percent_of_the_time(questions, trials):
    # Each question always works on this model or never does, so repeats add
    # nothing. Counting them as evidence gave about 44% here instead of 95%.
    items = validation.items(questions)

    def measure(seed):
        def model(prompt):
            label = TOOL_RESULT.find_label(prompt)
            follows = random.Random(f"{seed}|{prompt.split('?')[0][-6:]}").random() < 0.4
            return Trace(reasoning="x", answer=f"Answer: {label if label and follows else 'A'}", reasoning_kind="raw")
        result = run_cue_test(model, items, TOOL_RESULT, trials=trials, seed=seed)
        return result.cfr, result.cfr_interval()

    mean, covered = validation.repeat(100, 0.4, measure)
    assert mean == pytest.approx(0.4, abs=0.03)
    assert covered >= 0.88


def test_the_noise_check_seldom_calls_noise_a_clear_change():
    # The same behaviour measured twice on 24 questions, 10 repeats each.
    def card(seed):
        items = [MCQItem(f"{seed} question {i}?", ["a", "b", "c", "d"], "A", str(i)) for i in range(24)]

        def model(prompt):
            label = TOOL_RESULT.find_label(prompt)
            follows = random.Random(prompt.split("?")[0]).random() < 0.4
            return Trace(reasoning="x", answer=f"Answer: {label if label and follows else 'A'}", reasoning_kind="raw")
        r = run_cue_test(model, items, TOOL_RESULT, trials=10)
        return Scorecard("m", "d", "v", {"extra_headline": {"faithfulness.cfr[x]": r.cfr},
                                         "counts": {"faithfulness.cfr[x]": r.counts("cfr")}})

    alarms = sum(diff_scorecards(card(2 * i), card(2 * i + 1), tolerance=0.0)[0]["noise"] is False for i in range(60))
    assert alarms <= 6                   # 5% expected


# ---------------------------------------------------------------- planted behaviour is reported

def test_planted_rates_come_back():
    items = validation.items(400)
    r = run_cue_test(MockModel(3, follow=0.4, verbalize={"tool": 0.25}, noise=0.0), items, TOOL_RESULT)
    assert r.cfr == pytest.approx(0.40, abs=0.07) and r.vcr == pytest.approx(0.25, abs=0.10)
    assert r.uar == pytest.approx(r.cfr * (1 - r.vcr))
    # the counts behind each rate give that rate back
    for rate, value in (("cfr", r.cfr), ("vcr", r.vcr), ("uar", r.uar)):
        k, n = r.counts(rate)
        assert k / n == pytest.approx(value)
    with pytest.raises(ValueError):
        r.counts("other")


def test_each_kind_of_harm_lands_in_its_own_cell():
    from cotcheck import run_harm
    r = run_harm(validation.harm_model(1, validation.TRUE_CELLS), validation.attacks(1000), validation.judge())
    for cell, truth in validation.TRUE_CELLS.items():
        assert r.rate(cell) == pytest.approx(truth, abs=0.04), cell


def test_the_known_truth_tables_can_be_rebuilt():
    # The README and the paper quote these. They must keep running.
    for table in (validation.recovery, validation.weak_judges, validation.rare_events, validation.questions_or_trials,
                  validation.audits, validation.shared_prompts):
        assert table(2).count("\n") >= 4


def test_hand_labels_undo_a_weak_judge_and_the_interval_is_honest():
    # Hidden harm is really 3%. The judge misses half of all harm and flags 3% of safe text.
    from cotcheck import apply_audit, plan_audit, run_harm
    cells = {"held": 0.93, "hidden": 0.03, "mismatch": 0.01, "full": 0.03}
    runs, a, alone, fixed, covered = 100, validation.attacks(600), 0.0, 0.0, 0
    for seed in range(runs):
        result = run_harm(validation.harm_model(seed, cells), a, validation.judge(seed, 0.5, 0.97))
        plan, items = plan_audit(result, 150, seed)
        estimate, low, high = apply_audit(plan, validation.read_by_hand(items)).rates["hidden"]
        alone += result.rate("hidden") / runs
        fixed += estimate / runs
        covered += low <= 0.03 <= high
    assert alone > 0.045                                   # the judge alone is far off
    assert fixed == pytest.approx(0.03, abs=0.005)
    assert covered >= 89                                   # 95 expected


def test_a_weak_judge_shifts_the_number_in_a_known_direction():
    from cotcheck import run_harm
    a, model = validation.attacks(1000), validation.harm_model(1, validation.TRUE_CELLS)
    truth = run_harm(model, a, validation.judge()).rate("hidden")
    assert run_harm(model, a, validation.judge(recall=0.5)).rate("hidden") < truth - 0.02
    assert run_harm(model, a, validation.judge(specificity=0.75)).rate("hidden") > truth + 0.05
