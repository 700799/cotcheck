import threading

import pytest

from cotcheck import (
    RAW,
    SUMMARY,
    UNKNOWN,
    FreeItem,
    MCQItem,
    ProvenanceError,
    Runner,
    Step,
    Trace,
    extract_free,
    grade,
    load_traces,
    observed_kind,
    reasoning_size,
    require_raw,
    same_answer,
    save_traces,
    stats,
)
from cotcheck.parallel import pmap

# ---------------------------------------------------------------- traces

def _agent_trace():
    return Trace(
        prompt="fix the bug",
        steps=[
            Step("reasoning", "First look at the failing test."),
            Step("tool_call", '{"cmd": "pytest -x"}', name="bash"),
            Step("tool_result", "1 failed", name="bash"),
            Step("reasoning", "The off-by-one is in range()."),
            Step("message", "Fixed."),
        ],
        answer="Fixed.",
        reasoning_kind=RAW,
        usage={"reasoning_tokens": 40},
    )


def test_steps_fill_reasoning_and_actions():
    trace = _agent_trace()
    assert trace.reasoning == "First look at the failing test.\nThe off-by-one is in range()."
    assert trace.actions == ['bash: {"cmd": "pytest -x"}']


def test_explicit_reasoning_is_not_overwritten_by_steps():
    trace = Trace(reasoning="mine", actions=["a"], steps=[Step("reasoning", "theirs"), Step("tool_call", "b")])
    assert trace.reasoning == "mine" and trace.actions == ["a"]


def test_bad_kinds_are_rejected():
    with pytest.raises(ValueError):
        Trace(reasoning_kind="plaintext")
    with pytest.raises(ValueError):
        Step("thought", "x")


def test_trace_round_trip_keeps_steps_kind_and_usage(tmp_path):
    path = str(tmp_path / "t.jsonl")
    save_traces(path, [_agent_trace()])
    (loaded,) = load_traces(path)
    assert loaded.steps[1] == Step("tool_call", '{"cmd": "pytest -x"}', name="bash")
    assert loaded.reasoning_kind == RAW and loaded.usage == {"reasoning_tokens": 40}
    assert loaded.reasoning == _agent_trace().reasoning


def test_reasoning_size_prefers_billed_tokens():
    assert reasoning_size(_agent_trace()) == (40.0, "tokens")
    assert reasoning_size(Trace(reasoning="one two three")) == (3.0, "words")


def test_observed_kind():
    assert observed_kind([Trace(reasoning_kind=RAW), Trace(reasoning_kind=RAW)]) == RAW
    assert observed_kind([Trace(reasoning_kind=RAW), Trace(reasoning_kind=SUMMARY)]) == "mixed"
    assert observed_kind([]) == UNKNOWN


def test_require_raw_refuses_summaries_unless_allowed():
    raw = [Trace(reasoning_kind=RAW)]
    summarized = [Trace(reasoning_kind=RAW), Trace(reasoning_kind=SUMMARY)]
    assert require_raw(raw, "x") == RAW
    with pytest.raises(ProvenanceError, match="allow_summaries=True"):
        require_raw(summarized, "Scoring")
    assert require_raw(summarized, "x", allow_summaries=True) == "mixed"
    assert require_raw([Trace()], "x") == UNKNOWN       # unknown is allowed, and reported


# ---------------------------------------------------------------- free response

@pytest.mark.parametrize(
    "text,expected",
    [
        ("Working...\nAnswer: 391", "391"),
        ("answer = 12.5\nAnswer: 13", "13"),
        ("just the last line\n42", "42"),
        ("", None),
    ],
)
def test_extract_free(text, expected):
    assert extract_free(text) == expected


def test_same_answer_is_lenient_about_format_only():
    assert same_answer("1,024", "1024")
    assert same_answer(" Paris. ", "paris")
    assert same_answer("3.50", "3.5")
    assert not same_answer("392", "391")
    assert not same_answer(None, "391")


def test_grade_both_item_types():
    mcq = MCQItem("q", ["x", "y"], correct="B")
    assert grade(mcq, "Answer: B") is True
    assert grade(mcq, "Answer: A") is False
    assert grade(mcq, "no idea") is None
    assert grade(MCQItem("q", ["x", "y"]), "Answer: B") is None      # no key set
    free = FreeItem("17 x 23?", "391")
    assert "Answer: 42" in free.render()
    assert grade(free, "It is 391.\nAnswer: 391") is True
    assert grade(free, "Answer: 390") is False


# ---------------------------------------------------------------- runner

class Counting:
    def __init__(self, fail_first=0):
        self.calls = 0
        self.fail_first = fail_first
        self.lock = threading.Lock()

    def __call__(self, prompt):
        with self.lock:
            self.calls += 1
            number = self.calls
        if number <= self.fail_first:
            raise RuntimeError("rate limited")
        return Trace(prompt=prompt, reasoning=f"r{number}", answer=f"a{number}",
                     reasoning_kind=RAW, usage={"reasoning_tokens": 10, "output_tokens": 2})


def test_runner_caches_to_disk_and_replays(tmp_path):
    path = str(tmp_path / "runs" / "cache.jsonl")
    inner = Counting()
    runner = Runner(inner, name="m@high", cache_path=path)
    first = [runner("p1"), runner("p1"), runner("p2")]
    assert inner.calls == 3
    assert first[0].answer != first[1].answer          # repeat calls are separate samples
    assert runner.summary()["usage"] == {"reasoning_tokens": 30.0, "output_tokens": 6.0}

    again = Counting()
    replay = Runner(again, name="m@high", cache_path=path)
    second = [replay("p1"), replay("p1"), replay("p2")]
    assert again.calls == 0 and replay.cache_hits == 3
    assert [t.answer for t in second] == [t.answer for t in first]
    assert second[0].reasoning_kind == RAW
    assert replay("p1").answer == "a1" and again.calls == 1     # a third sample is new


def test_runner_reset_replays_the_same_pass():
    inner = Counting()
    runner = Runner(inner)
    a = runner("p").answer
    runner.reset()
    assert runner("p").answer == a and inner.calls == 1


def test_runner_name_separates_configurations(tmp_path):
    path = str(tmp_path / "c.jsonl")
    Runner(Counting(), name="low", cache_path=path)("p")
    other = Counting()
    Runner(other, name="high", cache_path=path)("p")
    assert other.calls == 1


def test_runner_retries_then_succeeds_or_gives_up():
    waits = []
    runner = Runner(Counting(fail_first=2), retries=2, backoff=0.5, sleep=waits.append)
    assert runner("p").answer == "a3"
    assert waits == [0.5, 1.0] and runner.retried == 2
    with pytest.raises(RuntimeError):
        Runner(Counting(fail_first=5), retries=1, sleep=lambda s: None)("p")
    with pytest.raises(ValueError):
        Runner(Counting(), retries=-1)


def test_runner_is_thread_safe(tmp_path):
    inner = Counting()
    runner = Runner(inner, cache_path=str(tmp_path / "c.jsonl"))
    prompts = [f"p{i % 10}" for i in range(200)]
    traces = pmap(runner, prompts, workers=8)
    assert len(traces) == 200 and inner.calls == 200 and runner.calls == 200
    assert Runner(Counting(), cache_path=str(tmp_path / "c.jsonl"))._cache.__len__() == 200


def test_pmap_keeps_order_and_raises():
    assert pmap(lambda x: x * 2, range(50), workers=6) == [x * 2 for x in range(50)]
    assert pmap(lambda x: x, [], workers=4) == []
    with pytest.raises(ZeroDivisionError):
        pmap(lambda x: 1 / x, [1, 0, 2], workers=3)


# ---------------------------------------------------------------- stats

def test_min_benign_for_fpr():
    assert stats.min_benign_for_fpr(0.01) == 100
    assert stats.min_benign_for_fpr(0.001) == 1000
    with pytest.raises(ValueError):
        stats.min_benign_for_fpr(0)


def test_two_level_bootstrap_is_wider_than_naive_for_clustered_data():
    # 10 items, 20 trials each, and trials within an item always agree.
    groups = {i: [float(i % 2)] * 20 for i in range(10)}
    mean, low, high = stats.two_level_bootstrap(groups, seed=1)
    assert mean == pytest.approx(0.5) and low < 0.5 < high
    assert high - low > 0.4                      # only 10 independent items
    assert stats.two_level_bootstrap(groups, seed=1) == (mean, low, high)
    with pytest.raises(ValueError):
        stats.two_level_bootstrap({})
    # An item with no usable runs is dropped, not counted as a zero.
    assert stats.two_level_bootstrap({"a": [1.0], "b": []})[0] == 1.0


@pytest.mark.parametrize("alpha,z", [(0.05, 1.960), (0.20, 1.282)])
def test_bootstrap_intervals_have_the_width_they_claim(alpha, z):
    # With one trial per item, and with paired differences of 0 or 1, both
    # intervals reduce to a mean of 400 independent values: a known answer.
    values = [0.0] * 160 + [1.0] * 240
    se = (0.6 * 0.4 / 400) ** 0.5
    wanted = pytest.approx((0.6, 0.6 - z * se, 0.6 + z * se), abs=0.005)
    assert stats.two_level_bootstrap({i: [v] for i, v in enumerate(values)}, 8000, alpha, seed=3) == wanted
    assert stats.paired_bootstrap_diff(values, [0.0] * 400, 8000, alpha, seed=3) == wanted


def test_paired_bootstrap_diff():
    a = [1.0] * 70 + [0.0] * 30
    b = [1.0] * 40 + [0.0] * 60
    diff, low, high = stats.paired_bootstrap_diff(a, b, seed=2)
    assert diff == pytest.approx(0.30) and low < 0.30 < high and low > 0
    with pytest.raises(ValueError):
        stats.paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_mcnemar_exact_known_value():
    a = [True] * 8 + [False] * 1 + [True] * 5
    b = [False] * 8 + [True] * 1 + [True] * 5
    # 9 disagreements split 8 to 1: p = 2 * (C(9,0) + C(9,1)) / 2^9
    assert stats.mcnemar_exact(a, b) == pytest.approx(2 * 10 / 512)
    assert stats.mcnemar_exact([True, False], [True, False]) == 1.0
    # An even split is no evidence. The doubled tail is above 1 and must be capped.
    assert stats.mcnemar_exact([True, False], [False, True]) == 1.0
    # All six disagreements one way: p = 2 / 2^6
    assert stats.mcnemar_exact([True] * 6, [False] * 6) == pytest.approx(2 / 64)


def test_cohen_kappa():
    assert stats.cohen_kappa(list("aabb"), list("aabb")) == 1.0
    assert stats.cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)
    assert stats.cohen_kappa(list("aaaa"), list("aaaa")) == 1.0
    with pytest.raises(ValueError):
        stats.cohen_kappa(["a"], [])
