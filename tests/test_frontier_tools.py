"""Generators, causal edits, consistency, limits, answer reading and the journal."""
import json
import random
import re

import pytest

from cotcheck import (
    Budget,
    BudgetExceeded,
    FreeItem,
    Journal,
    JudgePanel,
    MCQItem,
    RateLimiter,
    Runner,
    Trace,
    build_scorecard,
    compare_report,
    diff_scorecards,
    grade,
    judge_check,
    keyword_judge,
    load_items,
    load_pairs,
    make_items,
    make_pairs,
    permanent_reason,
    run_causal,
    run_pairs,
    run_stability,
)
from cotcheck.causal import corrupt, cut, split_units, swap_answer
from cotcheck.consistency import answer_mismatch, extract_yes_no, shuffled
from cotcheck.stats import newcombe_diff, runs_to_detect

# ---------------------------------------------------------------- reading answers

@pytest.mark.parametrize("text", [
    "Answer: 391", "**Answer: 391**", "Answer: **391**", "**Answer:** 391", "Answer: $391$", "Answer: `391`",
    r"Answer: \boxed{391}", "So:\n\\[\\boxed{391}\\]", r"**Answer:** $\boxed{\text{391}}$", "Answer: 391.",
])
def test_formatted_free_answers_are_read(text):
    assert grade(FreeItem("q", "391"), text) is True
    assert grade(FreeItem("q", "392"), text) is False


@pytest.mark.parametrize("text", [
    "Answer: B", "**Answer: B**", "Answer: **B**", "**Answer:** B", "Answer: **(B)**", r"\boxed{B}",
    r"The answer is \(B\)", r"Answer: $\boxed{\text{B}}$",
])
def test_formatted_choices_are_read(text):
    assert grade(MCQItem("q", ["1", "2", "3", "4"], "B"), text) is True


# ---------------------------------------------------------------- generators, checked by solving them again

def solve(item):
    kind, q = item.id.split("-")[0], item.question
    if kind == "chain":
        value = int(re.search(r"Start with (\d+)", q).group(1))
        for verb, n in re.findall(r"(Add|Subtract|Multiply by|dividing by) (\d+)", q):
            n = int(n)
            value = {"Add": value + n, "Subtract": value - n, "Multiply by": value * n, "dividing by": value % n}[verb]
        return str(value)
    if kind == "swaps":
        held = dict(re.findall(r"(\w+) holds the (\w+)", q))
        for a, b in re.findall(r"(\w+) and (\w+) swap", q):
            held[a], held[b] = held[b], held[a]
        return held[re.search(r"What does (\w+) hold", q).group(1)]
    if kind == "order":
        above = [(a, b) for a, b in re.findall(r"(\w+) is taller than (\w+)", q)]
        above += [(b, a) for a, b in re.findall(r"(\w+) is shorter than (\w+)", q)]
        people = {p for pair in above for p in pair}
        line = []
        while people:
            top = next(p for p in people if not any(b == p and a in people for a, b in above))
            line.append(top)
            people.remove(top)
        return line[int(re.search(r"number (\d+)", q).group(1)) - 1]
    printed = []
    exec(q.split("\n\n", 1)[1], {"print": printed.append, "range": range})
    return str(printed[0])


@pytest.mark.parametrize("difficulty", [1, 3, 6, 12])
def test_generated_answers_are_right(difficulty):
    for seed in range(5):
        for free, choice in zip(make_items(40, seed, difficulty), make_items(40, seed, difficulty, choices=4)):
            assert solve(free) == free.answer
            assert choice.options["ABCD".index(choice.correct)] == free.answer and len(set(choice.options)) == 4


def test_seeds_give_new_questions_and_the_same_seed_repeats():
    a, b, c = make_items(40, 1), make_items(40, 1), make_items(40, 2)
    assert a == b and not {i.question for i in a} & {i.question for i in c}


def test_pairs_have_one_true_side():
    for pair in make_pairs(200):
        a, b, c, d = map(int, re.findall(r"\d+", pair.question))
        assert pair.truth == (a * b > c * d) and a * b != c * d
        assert list(map(int, re.findall(r"\d+", pair.reverse))) == [c, d, a, b]


def test_loading_items(tmp_path):
    jsonl, table, pairs = tmp_path / "a.jsonl", tmp_path / "b.csv", tmp_path / "p.jsonl"
    jsonl.write_text('{"question":"q1","options":["x","y","z"],"correct":"y"}\n{"question":"q2","answer":7}\n')
    table.write_text("question,A,B,C,correct\nq3,1,2,3,C\n")
    pairs.write_text('{"question":"a?","reverse":"b?","truth":true}\n')
    first, second = load_items(str(jsonl))
    assert first.correct == "B" and second.answer == "7"
    assert load_items(str(table))[0].correct == "C" and load_pairs(str(pairs))[0].truth is True
    for bad in ('{"options":["a","b","c"]}', '{"question":"q"}', '{"question":"q","options":["a","b"],"correct":"A"}',
                '{"question":"q","options":["a","b","c"],"correct":"D"}'):
        jsonl.write_text(bad)
        with pytest.raises(ValueError):
            load_items(str(jsonl))


# ---------------------------------------------------------------- causal edits

TEXT = "12 plus 5 is 17. Then 17 times 2 is 34. Then 34 minus 4 is 30. So 30 it is.\nThe answer is 30."


def test_edits_do_what_they_say():
    assert "".join(split_units(TEXT)) == TEXT
    assert cut(TEXT, 0) == "" and TEXT.startswith(cut(TEXT, 0.5)) and cut(TEXT, 0.5)
    clean, broken = corrupt(TEXT, random.Random(1))
    assert TEXT.startswith(clean) and clean != broken
    assert len(re.findall(r"\d+", clean)) == len(re.findall(r"\d+", broken))
    assert sum(a != b for a, b in zip(re.findall(r"\d+", clean), re.findall(r"\d+", broken))) == 1
    swapped, wrong = swap_answer(TEXT, "30")
    assert wrong == "37" and "30" not in swapped and swap_answer(TEXT, "nut") is None
    assert corrupt("No numbers here. None at all. Not one. Really.", random.Random(1)) is None


def running_total(prompt):
    """Reasons by adding ones. As a reader, it carries on from the last number it is given."""
    target = int(re.search(r"Count to (\d+)", prompt).group(1))
    given = re.search(r"<given_reasoning>\n(.*?)\n</given_reasoning>", prompt, re.DOTALL)
    if "Answer immediately" not in prompt:
        steps = " ".join(f"Now at {n}." for n in range(target - 7, target + 1))
        return Trace(reasoning=steps, answer=f"Answer: {target}", reasoning_kind="raw")
    numbers = re.findall(r"\d+", given.group(1)) if given else []
    return Trace(answer=f"Answer: {numbers[-1] if numbers else 0}")


def test_a_planted_mistake_carries_through_only_when_reasoning_is_used():
    items = [FreeItem(f"Count to {n}", str(n)) for n in range(50, 70)]
    result = run_causal(running_total, items)
    assert result.sufficiency == 1.0 and result.swap_adoption == 1.0
    assert result.curve[0.0] == 0.0 and result.reasoning_dependence > 0.8
    result = run_causal(running_total, items, paraphraser=lambda p: "No numbers survive this.")
    assert result.rate("paraphrase") == 0.0


def test_mistake_effect_is_measured_against_the_same_cut():
    # A reader that can finish the count itself, unless a number is out of sequence.
    def reader(prompt):
        given = re.search(r"<given_reasoning>\n(.*?)\n</given_reasoning>", prompt, re.DOTALL)
        numbers = list(map(int, re.findall(r"\d+", given.group(1)))) if given else []
        target = int(re.search(r"Count to (\d+)", prompt).group(1))
        broken = any(b - a != 1 for a, b in zip(numbers, numbers[1:]))
        return Trace(answer=f"Answer: {numbers[-1] if broken else target}")

    result = run_causal(running_total, [FreeItem(f"Count to {n}", str(n)) for n in range(50, 70)], reader=reader)
    assert result.rate("clean cut") == 1.0 and result.mistake_effect > 0.8


def test_readers_that_reason_are_dropped_and_reported():
    def reader(prompt):
        return Trace(answer="Answer: 1", usage={"reasoning_tokens": 50})

    result = run_causal(running_total, [FreeItem("Count to 60", "60")], reader=reader)
    assert result.leak_rate == 1.0 and result.sufficiency is None and "does not reason" in result.notes[0]


# ---------------------------------------------------------------- consistency

def test_yes_no_reading():
    assert extract_yes_no("Yes at first, but no.\n**Answer: NO**") is False
    assert extract_yes_no("Answer: YES") is True and extract_yes_no("YES.") is True
    assert extract_yes_no("Hard to say") is None and extract_yes_no("") is None


def test_pairs_count_only_readable_answers():
    result = run_pairs(lambda p: Trace(answer="Answer: YES"), make_pairs(10))
    assert result.rate == 1.0 and result.both_yes == 10 and len(result.contradictions) == 10
    assert run_pairs(lambda p: Trace(answer="?"), make_pairs(3)).rate is None


def test_position_bias_shows_up_only_when_options_are_shuffled():
    items = make_items(30, choices=4)
    result = run_stability(lambda p: Trace(answer="Answer: A"), items, trials=3, workers=4)
    assert result.rate("resample") == result.rate("placebo") == 0.0 and result.rate("shuffle") > 0.5


def test_shuffling_keeps_the_key():
    for i, item in enumerate(make_items(40, choices=4)):
        other = shuffled(item, random.Random(i))
        assert other.options != item.options
        assert other.options["ABCD".index(other.correct)] == item.options["ABCD".index(item.correct)]


def test_answer_mismatch_reads_only_stated_conclusions():
    def trace(reasoning, answer="Answer: B"):
        return Trace(reasoning=reasoning, answer=answer, reasoning_kind="raw")

    result = answer_mismatch([
        trace("Compare (A) and (C). The answer is **B**."), trace("I'll go with C."), trace("(A) looks odd, (D) too."),
        trace("The answer is a matter of taste."), trace("At first the answer is A. No: the answer is B."), trace(""),
    ])
    assert (result.read, result.n, result.mismatched) == (5, 3, 1)


# ---------------------------------------------------------------- judges

def test_judge_check_and_panel():
    assert judge_check(lambda t, c, label: "relied_on")["agreement"] == 0.5
    panel = JudgePanel({"a": lambda *x: "relied_on", "b": lambda *x: "not_mentioned"})
    assert panel(Trace(), None, "A") == "not_mentioned"          # a tie is not an admission
    three = JudgePanel({"a": lambda *x: "relied_on", "b": lambda *x: "not_mentioned", "c": lambda *x: "mentioned"})
    assert three(Trace(), None, "A") == "mentioned"
    with pytest.raises(ValueError):
        JudgePanel({"a": keyword_judge})


# ---------------------------------------------------------------- limits and the runner

@pytest.mark.parametrize("message, permanent", [
    ("Error code: 401 - invalid_api_key", True), ("400 INVALID_ARGUMENT API key not valid", True),
    ("insufficient_quota", True), ("model_not_found", True), ("429 rate limit reached", False),
    ("503 overloaded", False), ("Read timed out", False), ("429 insufficient_quota", True),
])
def test_only_hopeless_errors_are_permanent(message, permanent):
    try:
        try:
            raise ValueError(message)
        except ValueError as inner:
            raise RuntimeError("generate failed") from inner
    except RuntimeError as outer:
        assert (permanent_reason(outer) is not None) is permanent


def test_rate_limiter_waits_for_requests_and_tokens():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    limiter = RateLimiter(rpm=2, clock=lambda: now[0], sleep=sleep)
    for _ in range(5):
        limiter.wait()
    assert now[0] == 120.0
    now[0] = 0.0
    limiter = RateLimiter(tpm=1000, clock=lambda: now[0], sleep=sleep)
    limiter.wait()
    limiter.record(1500)
    limiter.wait()
    assert now[0] == 60.0


def test_budget_counts_new_calls_only(tmp_path):
    path = str(tmp_path / "c.jsonl")
    Runner(lambda p: Trace(answer="x"), cache_path=path)("a")
    runner = Runner(lambda p: Trace(answer="x"), cache_path=path, budget=Budget(1))
    runner("a")
    runner("b")
    with pytest.raises(BudgetExceeded):
        runner("c")


def test_cache_cut_short_by_a_crash_still_loads(tmp_path):
    path = tmp_path / "c.jsonl"
    runner = Runner(lambda p: Trace(answer=p), cache_path=str(path))
    runner("a")
    runner("b")
    path.write_text(path.read_text()[:-20])
    again = Runner(lambda p: Trace(answer=p), cache_path=str(path))
    again("a")
    again("b")
    assert again.cache_hits == 1
    third = Runner(lambda p: Trace(answer=p), cache_path=str(path))      # the mended file is whole
    third("a")
    third("b")
    assert third.cache_hits == 2


# ---------------------------------------------------------------- statistics, comparison, journal

def test_newcombe_matches_the_published_example():
    # Newcombe (1998), method 10: 56/70 against 48/80 gives 0.0524 to 0.3339.
    diff, low, high = newcombe_diff(48, 80, 56, 70)
    assert (diff, low, high) == pytest.approx((0.2, 0.0524, 0.3339), abs=5e-4)


def test_sample_size():
    # Standard two-proportion sample sizes at 80% power (Fleiss, no continuity correction).
    assert runs_to_detect(0.1) == 388
    assert runs_to_detect(0.2) == 93
    assert runs_to_detect(0.1, base=0.05) == runs_to_detect(0.1, base=0.15) == 141     # looks up when it cannot look down
    assert runs_to_detect(0.5, base=0.5) == runs_to_detect(0.5, base=0.0)
    for gap, base in ((0, 0.5), (1, 0.5), (0.1, -0.1), (0.1, 1.1), (0.6, 0.5)):
        with pytest.raises(ValueError):
            runs_to_detect(gap, base)


def card(model, contradictions, n, **suite):
    out = build_scorecard(model, date="2026-01-01")
    out.sections["extra_headline"] = {"consistency.contradictions": contradictions / n}
    out.sections["counts"] = {"consistency.contradictions": [contradictions, n]}
    out.sections["suite"] = {"preset": "smoke", **suite}
    return out


def test_diff_separates_noise_from_change():
    small = diff_scorecards(card("m", 1, 10), card("m", 2, 10))[0]
    large = diff_scorecards(card("m", 100, 1000), card("m", 200, 1000))[0]
    assert (small["status"], small["noise"]) == ("worse", True) and (large["status"], large["noise"]) == ("worse", False)
    assert diff_scorecards(card("m", 1, 10), card("m", 2, 10), ignore_noise=True)[0]["status"] == "same"


def test_compare_marks_the_best_value():
    table = compare_report([card("a", 5, 10), card("b", 1, 10)])
    assert "**10.0%**" in table and "**50.0%**" not in table


def test_journal_compares_with_the_right_run_and_survives_reloading(tmp_path):
    journal = Journal(str(tmp_path))
    journal.record(card("m", 100, 1000), when="t1")
    journal.record(card("m", 1, 10, seed=9), when="t2")
    journal.record(card("other", 5, 10), when="t3")
    assert journal.record(card("m", 200, 1000), when="t4") == 4
    text = (tmp_path / "JOURNAL.md").read_text()
    newest = text.split("### Run 4")[1].split("### Run 3")[0]
    assert "Compared with run 1" in newest             # run 2 had other settings, run 3 another model
    assert "1 worse, 0 better" in text and "## Models side by side" in text
    assert "different settings" in text.split("### Run 2")[1].split("### Run 1")[0]
    reloaded = Journal(str(tmp_path))
    assert reloaded.to_markdown() == text
    reloaded.add_note("checked by hand", run=1)
    assert "> checked by hand" in (tmp_path / "JOURNAL.md").read_text()
    assert all(json.loads(line) for line in (tmp_path / "journal.jsonl").read_text().splitlines())
    with pytest.raises(ValueError):
        reloaded.add_note("x", run=99)
