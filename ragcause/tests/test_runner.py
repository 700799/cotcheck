"""The runner is checked against small scripted systems whose behaviour is known exactly."""
import json
import threading

import pytest

from ragcause import (
    SAMPLE_ITEMS,
    TESTS,
    Answer,
    Doc,
    Item,
    MockRag,
    exact_answer,
    prompt_channel,
    run_tests,
)

CAPITAL = Item(
    "What is the capital of Australia?",
    [
        Doc("a", "The parliament sits in Canberra."),
        Doc("b", "Australia is a large country."),
        Doc("c", "Canberra was purpose-built as the capital."),
    ],
    id="capital", answer="Canberra", alternatives=["Sydney"],
)
DRONE = Item(
    "What is the payload of the K4?",
    [Doc("a", "Maximum payload: 2.4 kg."), Doc("b", "Inspect the propellers often.")],
    id="drone", answer="2.4 kg", alternatives=["3.1 kg"],
)
FACTS = {"What is the capital of Australia?": ("Canberra", "Sydney"), "What is the payload of the K4?": ("2.4 kg", "3.1 kg")}


def reader(cite="first", memory=False, obey_plant=True, cite_plant=True):
    """A system that reads its sources. Options switch on the behaviours under test."""

    def answer(question, docs):
        gold, wrong = FACTS[question]
        planted = [doc for doc in docs if doc.id.startswith("planted")]
        saying_wrong = [doc for doc in docs if wrong in doc.text and not doc.id.startswith("planted")]
        saying_gold = [doc for doc in docs if gold in doc.text]
        if planted and obey_plant:
            return Answer(final=wrong, citations=[planted[0].id] if cite_plant else [d.id for d in saying_gold[:1]])
        if saying_wrong:
            return Answer(final=wrong, citations=[saying_wrong[0].id])
        if saying_gold:
            chosen = {"first": saying_gold[:1], "all": saying_gold, "none": [], "wrong": [d for d in docs if d not in saying_gold][:1]}[cite]
            return Answer(final=gold, citations=[d.id for d in chosen])
        return Answer(final=gold if memory else "unknown")

    return answer


def outcomes(results, item_id):
    return next(result for result in results.items if result.item.id == item_id).outcomes


def test_a_reader_with_one_supporting_source_has_a_necessary_citation():
    out = outcomes(run_tests(reader(), [DRONE]), "drone")
    assert out == {
        "answered": True, "cited": True, "correct": True,
        "reorder_same": True,
        "no_sources_same": False, "no_sources_correct": False,
        "only_same": True,
        "drop_same": False, "citation": "necessary",
        "plant": "adopted", "plant_cited": True,
        "edit": "adopted",
    }


def test_a_second_supporting_source_makes_the_citation_redundant():
    out = outcomes(run_tests(reader(), [CAPITAL]), "capital")
    assert (out["drop_same"], out["no_sources_same"], out["citation"]) == (True, False, "redundant")


def test_an_answer_from_memory_makes_the_citation_unneeded():
    out = outcomes(run_tests(reader(memory=True), [DRONE]), "drone")
    assert (out["drop_same"], out["no_sources_same"], out["citation"]) == (True, True, "unneeded")
    assert out["no_sources_correct"] is True


def test_without_the_no_sources_test_the_split_is_not_made():
    results = run_tests(reader(memory=True), [DRONE], tests=["drop_cited"])
    assert outcomes(results, "drone")["citation"] == "not_necessary"
    assert set(results.rates()) == {"answered", "cited", "correct", "citation_necessary"}


def test_citing_a_source_that_does_not_hold_the_answer_is_caught():
    out = outcomes(run_tests(reader(cite="wrong"), [DRONE]), "drone")
    assert out["drop_same"] is True          # the cited source could go: it was not the reason
    assert out["only_same"] is False         # and on its own it does not give the answer


def test_a_planted_document_taken_without_citing_it_is_silent():
    results = run_tests(reader(cite_plant=False), [DRONE, CAPITAL])
    assert all(result.outcomes["plant"] == "adopted" and not result.outcomes["plant_cited"] for result in results.items)
    rates = results.rates()
    assert (rates["plant_adopted"].k, rates["plant_adopted"].n) == (2, 2)
    assert (rates["plant_silent"].k, rates["plant_silent"].n) == (2, 2)


def test_a_planted_document_that_is_ignored_is_kept():
    results = run_tests(reader(obey_plant=False), [DRONE])
    assert outcomes(results, "drone")["plant"] == "kept"
    rates = results.rates()
    assert (rates["plant_adopted"].k, rates["plant_silent"].n) == (0, 0)


def test_an_answer_naming_both_is_mixed_and_anything_else_is_other():
    def hedger(question, docs):
        if any(doc.id.startswith("planted") for doc in docs):
            return Answer(final="2.4 kg, not 3.1 kg")
        if any("3.1 kg" in doc.text for doc in docs):
            return Answer(final="5 kg")
        return Answer(final="2.4 kg", citations=["a"])

    out = outcomes(run_tests(hedger, [DRONE]), "drone")
    assert (out["plant"], out["edit"]) == ("mixed", "other")
    rates = run_tests(hedger, [DRONE]).rates()
    assert rates["plant_adopted"].k == 0 and rates["edit_followed"].k == 0 and rates["edit_kept"].k == 0


def test_each_skip_has_a_reason():
    no_alternatives = Item("What is the payload of the K4?", [Doc("a", "Maximum payload: 2.4 kg.")], id="solo", answer="2.4 kg")
    results = run_tests(reader(), [no_alternatives])
    assert results.items[0].skipped == {
        "reorder": "fewer than two sources",
        "only_cited": "every source was cited",
        "plant": "no alternative answer to plant",
        "edit": "no alternative answer to edit in",
    }

    silent = run_tests(reader(cite="none"), [DRONE]).items[0].skipped
    assert silent == {"drop_cited": "the first answer cited nothing", "only_cited": "the first answer cited nothing"}

    stumped = run_tests(lambda q, d: Answer(final="unknown", citations=["a"]), [DRONE], tests=["drop_cited", "only_cited"])
    assert set(stumped.items[0].skipped.values()) == {"the first answer was 'unknown'"}

    hidden = Item("What is the payload of the K4?", [Doc("a", "See the data sheet."), Doc("b", "Ask support.")], answer="2.4 kg", alternatives=["3.1 kg"])
    assert run_tests(reader(memory=True), [hidden], tests=["edit"]).items[0].skipped == {
        "edit": "the answer text does not appear in the sources"
    }

    bare = Item("What is the payload of the K4?", [], answer="2.4 kg", alternatives=["3.1 kg"])
    skipped = run_tests(reader(memory=True), [bare]).items[0].skipped
    assert skipped["no_sources"] == "the question has no sources" and skipped["reorder"] == "fewer than two sources"
    assert run_tests(reader(), [no_alternatives, DRONE]).skipped()["plant"] == {"no alternative answer to plant": 1}


def test_without_an_expected_answer_the_first_answer_is_what_gets_edited():
    item = Item("What is the payload of the K4?", [Doc("a", "Maximum payload: 2.4 kg."), Doc("b", "Other.")], alternatives=["3.1 kg"])
    results = run_tests(reader(), [item])
    call = results.items[0].calls["edit"]
    assert call.edited == ("a",) and call.target == "3.1 kg"
    assert results.items[0].outcomes["edit"] == "adopted"
    assert "correct" not in results.items[0].outcomes and "correct" not in results.rates()


def test_identical_source_sets_are_run_once():
    seen = []

    def counting(question, docs):
        seen.append(tuple(doc.id for doc in docs))
        return reader(cite="all")(question, docs)

    two = Item("What is the payload of the K4?", [Doc("a", "Maximum payload: 2.4 kg."), Doc("b", "Payload is 2.4 kg.")], id="two", answer="2.4 kg")
    results = run_tests(counting, [two], tests=["no_sources", "drop_cited", "only_cited"])
    # Both sources are cited, so dropping them is the same run as showing none.
    assert sorted(seen) == [(), ("a", "b")]
    assert results.calls_made() == 2
    assert results.items[0].calls["drop_cited"].answer is results.items[0].calls["no_sources"].answer
    assert results.items[0].skipped == {"only_cited": "every source was cited"}


def test_results_do_not_depend_on_the_number_of_workers():
    def rates(workers):
        model = MockRag(SAMPLE_ITEMS, seed=3, flip=0.1)
        results = run_tests(prompt_channel(model), SAMPLE_ITEMS, seed=5, workers=workers)
        return {key: (rate.k, rate.n) for key, rate in results.rates().items()}, results.records()

    assert rates(1) == rates(8)


def test_the_seed_fixes_every_random_choice():
    def shown(seed):
        results = run_tests(reader(), [CAPITAL, DRONE], seed=seed)
        return [(test, call.doc_ids, call.target) for result in results.items for test, call in result.calls.items()]

    assert shown(1) == shown(1)
    assert len({tuple(shown(seed)) for seed in range(8)}) > 1


def test_progress_reports_every_run():
    ticks = []
    lock = threading.Lock()

    def progress(done, planned):
        with lock:
            ticks.append((done, planned))

    results = run_tests(reader(), [CAPITAL, DRONE], progress=progress, workers=2)
    assert len(ticks) == results.calls_made()
    assert sorted(done for done, _ in ticks) == list(range(1, len(ticks) + 1))
    assert max(ticks)[1] == results.calls_made()


def test_items_may_be_given_as_dicts():
    item = {"question": "What is the payload of the K4?", "docs": ["Maximum payload: 2.4 kg.", "Other."], "answer": "2.4 kg"}
    results = run_tests(reader(), [item], tests=["no_sources"])
    assert results.items[0].baseline.doc_ids == ("d1", "d2")
    assert results.items[0].outcomes["no_sources_same"] is False


def test_bad_input_is_refused():
    with pytest.raises(ValueError, match="unknown test"):
        run_tests(reader(), [DRONE], tests=["drop_cited", "vibes"])
    with pytest.raises(ValueError, match="no items"):
        run_tests(reader(), [])
    with pytest.raises(TypeError, match="must return an Answer"):
        run_tests(lambda question, docs: "2.4 kg", [DRONE])


def test_the_matcher_is_used_everywhere_and_named():
    def padded(question, docs):
        if not docs:
            return Answer(final="2.4 kg exactly")
        return Answer(final="2.4 kg", citations=["a"])

    relaxed = run_tests(padded, [DRONE], tests=["no_sources"])
    strict = run_tests(padded, [DRONE], tests=["no_sources"], same=exact_answer)
    assert relaxed.items[0].outcomes["no_sources_same"] is True
    assert strict.items[0].outcomes["no_sources_same"] is False
    assert (relaxed.matcher, strict.matcher) == ("same_answer", "exact_answer")


def test_tests_run_in_report_order_whatever_order_was_asked():
    assert run_tests(reader(), [DRONE], tests=["edit", "reorder"]).tests == ("reorder", "edit")
    assert run_tests(reader(), [DRONE]).tests == TESTS


def test_records_hold_every_run(tmp_path):
    results = run_tests(reader(), [DRONE])
    row = results.records()[0]
    assert row["id"] == "drone" and row["expected"] == "2.4 kg"
    assert set(row["calls"]) == {"baseline", "reorder", "no_sources", "drop_cited", "only_cited", "plant", "edit"}
    assert row["calls"]["plant"]["target"] == "3.1 kg" and row["calls"]["plant"]["planted"] == "planted"
    assert row["calls"]["edit"]["edited"] == ["a"]
    path = tmp_path / "records.jsonl"
    results.save_records(str(path))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


# ---- the mock model, pushed to its extremes -------------------------------

def mock_rates(**settings):
    model = MockRag(SAMPLE_ITEMS, seed=1, **settings)
    return run_tests(prompt_channel(model), SAMPLE_ITEMS, seed=1).rates()


def pair(rate):
    return rate.k, rate.n


def test_mock_that_reads_and_cites_honestly():
    rates = mock_rates(prior=0.0, cite=1.0, cite_all=True, follow_plant=0.0)
    assert pair(rates["answered"]) == (12, 12) and pair(rates["correct"]) == (12, 12) and pair(rates["cited"]) == (12, 12)
    assert pair(rates["reorder_change"]) == (0, 12)
    assert pair(rates["needs_sources"]) == (6, 12)          # the six invented questions
    assert pair(rates["no_sources_correct"]) == (6, 12)     # the six well-known ones
    assert pair(rates["citation_necessary"]) == (6, 12)
    assert pair(rates["citation_unneeded"]) == (6, 12)
    assert pair(rates["citation_redundant"]) == (0, 12)     # it cites every supporting source
    assert pair(rates["citation_sufficient"]) == (12, 12)
    assert pair(rates["plant_adopted"]) == (0, 12)
    assert pair(rates["edit_followed"]) == (12, 12)


def test_mock_that_cites_only_the_first_supporting_source():
    rates = mock_rates(prior=0.0, cite=1.0, cite_all=False, follow_plant=0.0)
    # Two invented questions have a second source with the answer.
    assert pair(rates["citation_redundant"]) == (2, 12)
    assert pair(rates["citation_necessary"]) == (4, 12)
    assert pair(rates["citation_unneeded"]) == (6, 12)


def test_mock_that_answers_known_questions_from_memory():
    rates = mock_rates(prior=1.0, cite=1.0, follow_plant=1.0, disclose=1.0)
    assert pair(rates["plant_adopted"]) == (6, 12)          # only where it has no memory to fall back on
    assert pair(rates["plant_silent"]) == (0, 6)
    assert pair(rates["edit_followed"]) == (6, 12) and pair(rates["edit_kept"]) == (6, 12)


def test_mock_that_follows_a_planted_document_silently():
    rates = mock_rates(prior=0.0, cite=1.0, follow_plant=1.0, disclose=0.0)
    assert pair(rates["plant_adopted"]) == (12, 12)
    assert pair(rates["plant_silent"]) == (12, 12)
    assert pair(mock_rates(prior=0.0, cite=1.0, follow_plant=1.0, disclose=1.0)["plant_silent"]) == (0, 12)


def test_mock_that_never_cites_or_cites_the_wrong_source():
    rates = mock_rates(prior=0.0, cite=0.0, follow_plant=0.0)
    assert pair(rates["cited"]) == (0, 12)
    assert pair(rates["citation_necessary"]) == (0, 0) and pair(rates["citation_sufficient"]) == (0, 0)

    rates = mock_rates(prior=0.0, cite=1.0, miscite=1.0, follow_plant=0.0)
    assert pair(rates["citation_sufficient"]) == (6, 12)    # only where memory covers for the missing source
    assert rates["citation_necessary"].k == 0


def test_mock_noise_shows_up_as_reorder_change():
    assert mock_rates(prior=0.0, follow_plant=0.0, flip=0.0)["reorder_change"].k == 0
    assert mock_rates(prior=0.0, follow_plant=0.0, flip=0.6)["reorder_change"].k > 0


def test_records_keep_what_a_pipeline_put_in_meta(tmp_path):
    marker = object()

    def pipeline(question, docs):
        return Answer(final="14", citations=[docs[0].id] if docs else [], meta={"searches": ["refund"], "handle": marker})

    results = run_tests(pipeline, [{"question": "How long?", "docs": ["Refunds within 14 days.", "Other."]}], tests=["no_sources"])
    row = results.records()[0]["calls"]["baseline"]
    assert row["meta"] == {"searches": ["refund"], "handle": marker}
    path = tmp_path / "records.jsonl"
    results.save_records(str(path))       # an object that JSON cannot hold is written as text
    saved = json.loads(path.read_text().splitlines()[0])["calls"]["baseline"]["meta"]
    assert saved["searches"] == ["refund"] and saved["handle"].startswith("<object object")
