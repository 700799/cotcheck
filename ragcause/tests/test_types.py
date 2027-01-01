import pytest

from ragcause import Answer, Doc, Item, exact_answer, is_abstention, matches_any, normalize, same_answer


def test_doc_coerce_accepts_strings_dicts_and_docs():
    assert Doc.coerce("plain text", 0) == Doc(id="d1", text="plain text")
    assert Doc.coerce({"text": "t", "title": "T"}, 2) == Doc(id="d3", text="t", title="T")
    assert Doc.coerce({"id": 7, "text": "t"}, 0).id == "7"
    doc = Doc(id="x", text="t")
    assert Doc.coerce(doc, 5) is doc


def test_doc_coerce_rejects_bad_input():
    with pytest.raises(ValueError, match="no 'text'"):
        Doc.coerce({"title": "only a title"}, 0)
    with pytest.raises(TypeError, match="document 2"):
        Doc.coerce(42, 1)


def test_item_validates_question_and_document_ids():
    with pytest.raises(ValueError, match="empty question"):
        Item(question="  ", docs=["a"])
    with pytest.raises(ValueError, match="two documents with id 'a'"):
        Item(question="q?", docs=[Doc("a", "one"), Doc("a", "two")])


def test_item_from_dict_keeps_unknown_keys_in_meta():
    item = Item.from_dict(
        {"question": "q?", "docs": ["one", {"id": "k", "text": "two"}], "answer": 5, "source": "wiki", "meta": {"x": 1}}
    )
    assert [doc.id for doc in item.docs] == ["d1", "k"]
    assert item.answer == "5"
    assert item.meta == {"x": 1, "source": "wiki"}
    assert Item.from_dict(item.to_dict()).to_dict() == item.to_dict()


def test_item_accepted_lists_answer_then_aliases():
    assert Item("q?", ["d"], answer="Jane Austen", aliases=["Austen"]).accepted() == ("Jane Austen", "Austen")
    assert Item("q?", ["d"]).accepted() == ()


def test_answer_citations_become_a_tuple():
    assert Answer(final="x", citations=["a", "b"]).citations == ("a", "b")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The Hague", "hague"),
        ("  São   Paulo ", "sao paulo"),
        ("2.4 kg", "2.4 kg"),
        ("12,500", "12500"),
        ("U.S.", "us"),
        ("Canberra, Australia", "canberra australia"),
        ("A", "a"),
        ("well-known", "well known"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize(text, expected):
    assert normalize(text) == expected


@pytest.mark.parametrize(
    "text", ["unknown", "Unknown.", "N/A", "I don't know", "unknown (the sources do not say)", "", "Not specified in the sources"]
)
def test_abstentions(text):
    assert is_abstention(text)


@pytest.mark.parametrize("text", ["Na", "None", "A", "Canberra", "1989", "No"])
def test_real_answers_are_not_abstentions(text):
    assert not is_abstention(text)


def test_same_answer_matches_after_normalizing():
    assert same_answer("Canberra", "canberra.")
    assert same_answer("Jane Austen", "Austen")           # one contains the other
    assert same_answer("100", "100 degrees Celsius")
    assert not same_answer("Canberra", "Sydney")
    assert not same_answer("2.4 kg", "24 kg")             # the decimal point matters
    assert not same_answer("14", "140")                   # whole words only
    assert not same_answer("A", "B")


def test_same_answer_treats_refusals_as_their_own_class():
    assert same_answer("unknown", "I don't know")
    assert not same_answer("unknown", "Canberra")
    assert not same_answer("Canberra", "")


def test_exact_answer_has_no_containment_rule():
    assert exact_answer("Canberra", "the Canberra")
    assert not exact_answer("Jane Austen", "Austen")


def test_matches_any_uses_the_given_matcher():
    assert matches_any("Austen", ["Jane Austen", "J. Austen"])
    assert not matches_any("Austen", ["Jane Austen"], same=exact_answer)
    assert not matches_any("Austen", [])
