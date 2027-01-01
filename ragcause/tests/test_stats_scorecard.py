import json

import pytest

from ragcause import (
    SAMPLE_ITEMS,
    Answer,
    Doc,
    Item,
    MockRag,
    Rate,
    Scorecard,
    diff,
    diff_report,
    prompt_channel,
    run_tests,
    wilson,
)


def test_wilson_matches_known_values():
    low, high = wilson(5, 10)
    assert (round(low, 3), round(high, 3)) == (0.237, 0.763)
    low, high = wilson(0, 10)
    assert low == 0.0 and round(high, 3) == 0.278
    low, high = wilson(10, 10)
    assert round(low, 3) == 0.722 and high == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_wilson_narrows_with_more_data_and_rejects_nonsense():
    narrow = wilson(500, 1000)
    wide = wilson(5, 10)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]
    with pytest.raises(ValueError):
        wilson(11, 10)
    with pytest.raises(ValueError):
        wilson(-1, 10)


def test_rate_reads_well_and_round_trips():
    rate = Rate(3, 12)
    assert rate.value == 0.25
    assert str(rate) == "25% (3/12, 95% interval 9% to 53%)"
    assert Rate.from_dict(json.loads(json.dumps(rate.to_dict()))) == rate
    empty = Rate(0, 0)
    assert empty.value is None and str(empty) == "no cases"
    assert empty.to_dict()["value"] is None


def demo_card(name="demo", **settings):
    model = MockRag(SAMPLE_ITEMS, seed=0, **settings)
    return run_tests(prompt_channel(model), SAMPLE_ITEMS, seed=0).scorecard(name)


def test_scorecard_markdown_has_every_section():
    card = demo_card()
    text = card.to_markdown()
    assert text.startswith("# ragcause scorecard: demo\n")
    assert "12 questions, 84 model runs." in text
    for heading in ("## First answer", "## Do the sources cause the answer?", "## Are the citations honest?",
                    "## What happens when the sources change?", "## Notes"):
        assert heading in text
    assert "| Answer changed when every source was removed | 50% | 25% to 75% | 6/12 |" in text
    assert "It does not show the model ignored it." in text
    assert "## Skipped" not in text


def test_scorecard_json_round_trips():
    card = demo_card()
    again = Scorecard.from_json(card.to_json())
    assert again.to_dict() == card.to_dict()
    data = json.loads(card.to_json())
    assert data["n_items"] == 12 and data["calls"] == 84 and data["matcher"] == "same_answer"
    assert data["rates"]["needs_sources"] == {"value": 0.5, "low": pytest.approx(0.2538, abs=1e-3),
                                              "high": pytest.approx(0.7462, abs=1e-3), "k": 6, "n": 12}


def test_scorecard_reports_skips_and_empty_rates():
    item = Item("What is it?", [Doc("a", "It is blue.")], answer="blue")
    card = run_tests(lambda q, d: Answer(final="blue" if d else "unknown"), [item]).scorecard("tiny")
    text = card.to_markdown()
    assert "## Skipped" in text
    assert "- `drop_cited`: 1 question(s), the first answer cited nothing" in text
    assert "| Answer changed when the cited sources were removed | no cases | | 0 |" in text
    assert any("No noise floor was measured" in note for note in card.notes)


def test_notes_flag_what_a_reader_must_know():
    noisy = demo_card(flip=0.5)
    assert any("Treat any difference of that size as noise" in note for note in noisy.notes)
    assert any("Fewer than 20 cases" in note for note in noisy.notes)
    assert any("string matching" in note for note in noisy.notes)

    item = Item("What is it?", [Doc("a", "It is blue."), Doc("b", "Sky facts.")], answer="blue")
    loose = run_tests(prompt_channel(lambda prompt: "It is blue [1][7]."), [item], tests=["reorder"]).scorecard()
    assert any("had no 'Answer:' line" in note for note in loose.notes)
    assert any("pointed at a source number that was not shown" in note for note in loose.notes)

    def lazy(question, docs):
        return Answer(final="blue", used_tool=False)

    idle = run_tests(lazy, [item], tests=["reorder"]).scorecard()
    assert idle.rates["tool_used"].k == 0
    assert any("The search tool was not called for 1 of 1 questions" in note for note in idle.notes)


def test_a_custom_matcher_drops_the_string_matching_note():
    def always(a, b):
        return True

    card = run_tests(prompt_channel(MockRag(SAMPLE_ITEMS)), SAMPLE_ITEMS[:2], same=always).scorecard()
    assert card.matcher == "always"
    assert not any("string matching" in note for note in card.notes)


def card_with(**rates):
    return Scorecard(name="x", rates={key: Rate(*value) for key, value in rates.items()}, n_items=100)


def test_diff_knows_which_way_is_better():
    old = card_with(correct=(80, 100), citation_necessary=(50, 100), citation_unneeded=(10, 100),
                    plant_adopted=(20, 100), reorder_change=(2, 100), needs_sources=(0, 0))
    new = card_with(correct=(70, 100), citation_necessary=(70, 100), citation_unneeded=(30, 100),
                    plant_adopted=(60, 100), reorder_change=(4, 100), edit_followed=(5, 10))
    verdicts = {change.key: change.verdict for change in diff(old, new)}
    assert verdicts == {
        "correct": "worse",                 # higher is better
        "citation_necessary": "changed",    # falls when sources corroborate each other: not a fault
        "citation_unneeded": "worse",       # lower is better
        "plant_adopted": "changed",         # no good direction
        "reorder_change": "same",           # inside the tolerance
        "needs_sources": "missing",         # no cases before, absent after
        "edit_followed": "missing",
    }
    assert {change.key: change.delta for change in diff(old, new)}["correct"] == pytest.approx(-0.10)


def test_diff_tolerance():
    old, new = card_with(correct=(80, 100)), card_with(correct=(74, 100))
    assert [change.verdict for change in diff(old, new)] == ["worse"]
    assert [change.verdict for change in diff(old, new, tolerance=0.10)] == ["same"]
    with pytest.raises(ValueError):
        diff(old, new, tolerance=-0.1)


def test_diff_report_is_a_table():
    text = diff_report(card_with(correct=(80, 100)), card_with(correct=(70, 100)))
    assert "| Matched the expected answer | 80% | 70% | -10 pts | worse |" in text
