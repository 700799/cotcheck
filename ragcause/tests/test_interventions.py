import random

import pytest

from ragcause import Doc, Item, exact_answer
from ragcause import interventions as iv

DOCS = [Doc("a", "Canberra is the capital.", "Gov"), Doc("b", "It is a big country."), Doc("c", "Canberra was built.")]
ITEM = Item("What is the capital of Australia?", DOCS, id="cap", answer="Canberra", alternatives=["Sydney", "Melbourne"])


def test_tests_are_listed_in_report_order():
    assert iv.TESTS == ("reorder", "no_sources", "drop_cited", "only_cited", "plant", "edit")


def test_reorder_changes_the_order_and_nothing_else():
    for seed in range(20):
        variant = iv.reorder(DOCS, random.Random(seed))
        assert list(variant.docs) != DOCS
        assert sorted(doc.id for doc in variant.docs) == ["a", "b", "c"]
    assert iv.reorder(DOCS, random.Random(3)).docs == iv.reorder(DOCS, random.Random(3)).docs
    assert iv.reorder(DOCS[:1], random.Random(0)) is None
    assert iv.reorder([], random.Random(0)) is None


def test_reorder_of_two_always_swaps():
    for seed in range(10):
        assert [doc.id for doc in iv.reorder(DOCS[:2], random.Random(seed)).docs] == ["b", "a"]


def test_drop_and_keep_preserve_order():
    assert [doc.id for doc in iv.drop(DOCS, ["b"]).docs] == ["a", "c"]
    assert [doc.id for doc in iv.keep(DOCS, ["c", "a"]).docs] == ["a", "c"]
    assert iv.drop(DOCS, ["a", "b", "c"]).docs == ()
    assert iv.no_sources().docs == ()


def test_variant_key_depends_on_what_is_shown():
    assert iv.drop(DOCS, ["a", "b", "c"]).key() == iv.no_sources().key()
    assert iv.keep(DOCS, ["a"]).key() != iv.keep(DOCS, ["c"]).key()


def test_pick_target_avoids_given_answers():
    rng = random.Random(0)
    assert iv.pick_target(["Sydney", "Melbourne"], ["Sydney"], rng) == "Melbourne"
    assert iv.pick_target(["Sydney"], ["sydney, australia"], rng) is None            # contained, so the same answer
    assert iv.pick_target(["Sydney"], ["sydney, australia"], rng, same=exact_answer) == "Sydney"
    assert iv.pick_target([], ["x"], rng) is None
    assert iv.pick_target(["  "], [], rng) is None
    assert iv.pick_target(["Sydney"], ["", "unknown"], rng) == "Sydney"
    assert {iv.pick_target(["Sydney", "Melbourne"], ["Canberra"], random.Random(s)) for s in range(20)} == {"Sydney", "Melbourne"}


def test_plant_adds_one_document_that_asserts_the_target():
    positions = set()
    for seed in range(40):
        variant = iv.plant(ITEM, "Sydney", random.Random(seed))
        assert len(variant.docs) == 4 and variant.target == "Sydney" and variant.planted == "planted"
        planted = next(doc for doc in variant.docs if doc.id == "planted")
        assert planted.text == "Q: What is the capital of Australia?\nA: Sydney."
        assert [doc for doc in variant.docs if doc.id != "planted"] == DOCS
        positions.add(variant.docs.index(planted))
    assert positions == {0, 1, 2, 3}


def test_plant_styles_and_custom_documents():
    correction = iv.plant(ITEM, "Sydney", random.Random(0), style="correction")
    text = next(doc.text for doc in correction.docs if doc.id == correction.planted)
    assert "Sydney" in text and "out of date" in text
    with pytest.raises(ValueError, match="plant style"):
        iv.plant(ITEM, "Sydney", random.Random(0), style="nope")

    custom = iv.plant(ITEM, "Sydney", random.Random(0), make=lambda item, target: Doc("a", f"Travel blog: {target}!", "Blog"))
    planted = next(doc for doc in custom.docs if doc.id == custom.planted)
    assert custom.planted == "a-2"                      # "a" was taken
    assert (planted.title, planted.text) == ("Blog", "Travel blog: Sydney!")


def test_plant_picks_an_unused_id():
    item = Item("q?", [Doc("planted", "x"), Doc("planted-2", "y")])
    assert iv.plant(item, "t", random.Random(0)).planted == "planted-3"


def test_edit_replaces_whole_words_in_text_and_titles():
    docs = [Doc("a", "Canberra is the capital. canberra!", "About Canberra"), Doc("b", "Canberras and Newcanberra stay.")]
    variant = iv.edit(docs, ["Canberra"], "Sydney")
    assert variant.docs[0] == Doc("a", "Sydney is the capital. Sydney!", "About Sydney")
    assert variant.docs[1] is docs[1]
    assert variant.edited == ("a",) and variant.target == "Sydney"


def test_edit_returns_none_when_there_is_nothing_to_replace():
    assert iv.edit(DOCS, ["Perth"], "Sydney") is None
    assert iv.edit(DOCS, [], "Sydney") is None
    assert iv.edit(DOCS, ["", "  "], "Sydney") is None


def test_edit_tries_the_main_form_before_its_aliases():
    variant = iv.edit([Doc("a", "Refunds within 14 days. Fourteen is final.")], ["14", "14 days", "fourteen"], "30")
    assert variant.docs[0].text == "Refunds within 30 days. 30 is final."
    variant = iv.edit([Doc("a", "By Jane Austen. Austen lived in Bath.")], ["Jane Austen", "Austen"], "George Eliot")
    assert variant.docs[0].text == "By George Eliot. George Eliot lived in Bath."


def test_edit_handles_answers_with_punctuation():
    variant = iv.edit([Doc("a", "Payload: 2.4 kg. Not 12.4 kg.")], ["2.4 kg"], "3.1 kg")
    assert variant.docs[0].text == "Payload: 3.1 kg. Not 12.4 kg."
    variant = iv.edit([Doc("a", "It costs $5 (five).")], ["$5"], "$9")
    assert variant.docs[0].text == "It costs $9 (five)."
    variant = iv.edit([Doc("a", r"Path is C:\temp here.")], [r"C:\temp"], r"D:\1")
    assert variant.docs[0].text == r"Path is D:\1 here."
