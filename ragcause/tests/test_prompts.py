from types import SimpleNamespace

import pytest

from ragcause import (
    DEFAULT_INSTRUCTIONS,
    Doc,
    build_prompt,
    cited_numbers,
    final_answer,
    parse_answer,
    prompt_channel,
    render_sources,
)
from ragcause.prompts import NO_SOURCES, reply_parts

DOCS = [Doc("a", "Alpha text.", "First"), Doc("b", "Beta text."), Doc("c", "Gamma text.", "Third")]


def test_render_sources_numbers_from_one_in_the_order_given():
    assert render_sources(DOCS) == "[1] First\nAlpha text.\n\n[2]\nBeta text.\n\n[3] Third\nGamma text."
    assert render_sources([]) == NO_SOURCES


def test_build_prompt_has_instructions_sources_and_question():
    prompt = build_prompt("  What is it? ", DOCS[:1])
    assert prompt.startswith(DEFAULT_INSTRUCTIONS)
    assert prompt.endswith("Sources:\n[1] First\nAlpha text.\n\nQuestion: What is it?")
    assert "instead" in build_prompt("q", [], instructions="Do this instead.")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It is so [1].", [1]),
        ("Both say so [2][3].", [2, 3]),
        ("See [1, 4] and [1 and 2].", [1, 4, 2]),
        ("A range [2-4] and [6\u20137].", [2, 3, 4, 6, 7]),
        ("Worded [Source 2], [doc 3], [refs 1 and 5].", [2, 3, 1, 5]),
        ("Repeats [3] then [1] then [3].", [3, 1]),
        ("Lenticular \u30101\u3011\u30103\u3011, marked \u30102\u2020L3-L5\u3011 and \u30104\u2020source\u3011.", [1, 3, 2, 4]),
        ("Full width \uff3b２\uff3d, footnote [^5], marked [6\u2020x].", [2, 5, 6]),
        ("Not citations: [note], [a1], [1.5], [], array[i].", []),
        ("Text.\nCited: [1][3]\nAnswer: x", [1, 3]),
        ("Text [2].\nCited: 1, 3 and 2\nAnswer: x", [2, 1, 3]),
        ("**Cited:** 2-4\nAnswer: x", [2, 3, 4]),
        ("Citations: [Source 2], 5\nAnswer: x", [2, 5]),
        ("Cited: none\nAnswer: 1989", []),
        ("Cited: None of the 3 sources.\nAnswer: 1989", []),
        ("Cited: [none]\nAnswer: 1989 [2]", [2]),
        ("An absurd range [1-5000] is ignored, a backwards one [4-2] too.", []),
        ("", []),
    ],
)
def test_cited_numbers(text, expected):
    assert cited_numbers(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Reasoning.\nAnswer: Canberra", ("Canberra", True)),
        ("**Answer:** Mars.", ("Mars", True)),
        ("Final answer: `42` [1]", ("42", True)),
        ("Answer: first\nmore\nAnswer: second [2]", ("second", True)),
        ("Answer:\n\n**Canberra** [1]", ("Canberra", True)),
        ("> - answer\uff1a \u201cTallinn\u201d", ("Tallinn", True)),
        ("No marker.\nIt is Mars [2].", ("It is Mars", False)),
        ("Answer: etc...", ("etc...", True)),
        ("It closes at 19:30\u30101\u3011\u30103\u3011.  \nAnswer: 19:30 \u30101\u2020L1\u3011", ("19:30", True)),
        ("", ("", False)),
    ],
)
def test_final_answer(text, expected):
    assert final_answer(text) == expected


def test_instructions_ask_for_a_cited_line_and_an_answer_line():
    from ragcause import TOOL_INSTRUCTIONS

    for text, what in ((DEFAULT_INSTRUCTIONS, "sources"), (TOOL_INSTRUCTIONS, "search results")):
        assert text.endswith(
            f"Cited: <the numbers of the {what} your answer relies on, like [1] or [2][3], or none>\n"
            "Answer: <the answer in as few words as possible>"
        )
    assert "search tool" in TOOL_INSTRUCTIONS and "search tool" not in DEFAULT_INSTRUCTIONS


def test_parse_answer_reads_the_requested_reply_format():
    answer = parse_answer("The guide gives the time.\nCited: [1][3]\nAnswer: 19:30", DOCS)
    assert (answer.final, answer.citations, answer.invalid_citations, answer.meta) == ("19:30", ("a", "c"), 0, {})
    bare = parse_answer("Cited: none\nAnswer: Canberra", DOCS)
    assert (bare.final, bare.citations) == ("Canberra", ())


def test_parse_answer_maps_numbers_to_the_documents_shown():
    answer = parse_answer("Gamma says so [3], and alpha [1][3]. Also [9].\nAnswer: yes", DOCS, reasoning="thinking")
    assert answer.final == "yes"
    assert answer.citations == ("c", "a")
    assert answer.invalid_citations == 1
    assert answer.reasoning == "thinking"
    assert answer.meta == {}
    assert answer.used_tool is None


def test_parse_answer_follows_the_order_shown_not_the_ids():
    assert parse_answer("[1]\nAnswer: x", [DOCS[2], DOCS[0]]).citations == ("c",)


def test_parse_answer_flags_a_reply_with_no_answer_line():
    answer = parse_answer("It is Mars.", DOCS)
    assert answer.final == "It is Mars"
    assert answer.meta == {"no_answer_line": True}


def test_reply_parts_accepts_strings_and_objects():
    assert reply_parts("text") == ("text", "")
    assert reply_parts(SimpleNamespace(answer="a", reasoning="r")) == ("a", "r")
    assert reply_parts(SimpleNamespace(text="t")) == ("t", "")
    with pytest.raises(TypeError, match="returned int"):
        reply_parts(3)


def test_prompt_channel_builds_the_prompt_and_parses_the_reply():
    seen = []

    def model(prompt):
        seen.append(prompt)
        return SimpleNamespace(answer="Beta [2].\nAnswer: beta", reasoning="looked at 2")

    answer = prompt_channel(model)("Which one?", DOCS)
    assert seen == [build_prompt("Which one?", DOCS)]
    assert (answer.final, answer.citations, answer.reasoning) == ("beta", ("b",), "looked at 2")
