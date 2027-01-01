import json
import re
import subprocess
import sys

import pytest
from conftest import chat_reply

from ragcause import SAMPLE_ITEMS, Item, Scorecard, __version__, load_items, save_items
from ragcause.cli import main
from ragcause.mock import _mentions

# ---- the sample questions ---------------------------------------------------

def test_sample_items_are_well_formed():
    assert len(SAMPLE_ITEMS) == 12
    assert len({item.id for item in SAMPLE_ITEMS}) == 12
    assert sum(1 for item in SAMPLE_ITEMS if item.meta["well_known"]) == 6
    for item in SAMPLE_ITEMS:
        assert item.answer and len(item.alternatives) == 2 and len(item.docs) == 3


def test_sample_sources_support_the_answer_and_never_an_alternative():
    two_supporting = 0
    for item in SAMPLE_ITEMS:
        supporting = [doc for doc in item.docs if _mentions(f"{doc.title}\n{doc.text}", item.answer)]
        assert supporting, item.id
        two_supporting += len(supporting) == 2
        for doc in item.docs:
            for alternative in item.alternatives:
                assert not _mentions(f"{doc.title}\n{doc.text}", alternative), (item.id, doc.id, alternative)
        # The question itself must not give the answer away, or name an alternative.
        for form in (*item.accepted(), *item.alternatives):
            assert not _mentions(item.question, form), (item.id, form)
    assert two_supporting == 4


def test_items_round_trip_through_a_file(tmp_path):
    path = tmp_path / "items.jsonl"
    save_items(SAMPLE_ITEMS, str(path))
    assert [item.to_dict() for item in load_items(str(path))] == [item.to_dict() for item in SAMPLE_ITEMS]


def test_load_items_reads_the_short_form_and_names_the_bad_line(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text('{"question": "q1?", "docs": ["one", "two"]}\n\n{"question": "q2?", "docs": [{"text": "t"}], "answer": "x"}\n')
    items = load_items(str(path))
    assert [len(item.docs) for item in items] == [2, 1] and items[1].answer == "x"

    path.write_text('{"question": "q1?", "docs": ["one"]}\n{"question": "", "docs": ["one"]}\n')
    with pytest.raises(ValueError, match="line 2: item has an empty question"):
        load_items(str(path))
    path.write_text('{"question": "q1?", "docs": [{"title": "no text"}]}\n')
    with pytest.raises(ValueError, match="line 1: document 1 has no 'text'"):
        load_items(str(path))
    path.write_text("not json\n")
    with pytest.raises(ValueError, match="line 1"):
        load_items(str(path))
    path.write_text("\n")
    with pytest.raises(ValueError, match="holds no questions"):
        load_items(str(path))


# ---- the command line -------------------------------------------------------

def test_demo_prints_a_scorecard_and_saves_it(tmp_path, capsys):
    out_json, out_md = tmp_path / "out" / "card.json", tmp_path / "card.md"
    assert main(["demo", "--out", str(out_json)]) == 0
    printed = capsys.readouterr().out
    assert "scripted mock model, not a real one" in printed
    assert "# ragcause scorecard: mock-model@0" in printed
    card = Scorecard.from_json(out_json.read_text(encoding="utf-8"))
    assert card.n_items == 12 and card.version == __version__
    assert main(["demo", "--seed", "2", "--out", str(out_md)]) == 0
    assert out_md.read_text(encoding="utf-8").startswith("# ragcause scorecard: mock-model@2")


def test_demo_is_the_same_every_time(capsys):
    main(["demo"])
    first = capsys.readouterr().out
    main(["demo"])
    assert capsys.readouterr().out == first


def test_no_command_prints_help_and_version_works(capsys):
    assert main([]) == 0
    assert "usage: ragcause" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out.strip() == f"ragcause {__version__}"


def test_module_entry_point_runs():
    done = subprocess.run([sys.executable, "-m", "ragcause.cli", "--version"], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == f"ragcause {__version__}"


def write_card(path, name, **rates):
    card = {"name": name, "n_items": 100, "rates": {key: {"k": k, "n": n} for key, (k, n) in rates.items()}}
    path.write_text(json.dumps(card))
    return str(path)


def test_diff_exits_with_one_only_when_something_got_worse(tmp_path, capsys):
    old = write_card(tmp_path / "old.json", "v1", correct=(80, 100), plant_adopted=(20, 100))
    worse = write_card(tmp_path / "worse.json", "v2", correct=(60, 100), plant_adopted=(20, 100))
    moved = write_card(tmp_path / "moved.json", "v2", correct=(80, 100), plant_adopted=(70, 100))
    assert main(["diff", old, worse]) == 1
    assert "Worse by more than 5%: correct" in capsys.readouterr().out
    assert main(["diff", old, moved]) == 0                      # a change with no good direction does not fail
    assert "Nothing got worse" in capsys.readouterr().out
    assert main(["diff", old, worse, "--tolerance", "0.25"]) == 0


def scripted_model(body):
    """Plays a model that reads its sources and cites the one holding the answer."""
    prompt = body["messages"][-1]["content"]
    sources = prompt.split("Sources:\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
    for block in sources.split("\n\n"):
        found = re.search(r"closes at (\d\d:\d\d)|A: (\d\d:\d\d)", block)
        if found:
            return chat_reply(f"It says so [{block[1]}].\nAnswer: {found.group(1) or found.group(2)}")
    return chat_reply("Nothing here.\nAnswer: unknown")


def test_run_against_an_endpoint_writes_scorecard_records_and_cache(tmp_path, capsys, endpoint, monkeypatch):
    endpoint.default = scripted_model
    items = tmp_path / "items.jsonl"
    save_items([Item(
        "When does the library close?",
        ["The library closes at 19:30 on weekdays.", "Bags go in the lockers."],
        id="lib", answer="19:30", alternatives=["21:00"],
    )], str(items))
    monkeypatch.setenv("MY_KEY", "sk-from-env")
    out, records, cache = tmp_path / "card.json", tmp_path / "records.jsonl", tmp_path / "cache.jsonl"
    argv = ["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "test-model",
            "--api-key-env", "MY_KEY", "--out", str(out), "--records", str(records), "--cache", str(cache), "--quiet"]
    assert main(argv) == 0
    printed = capsys.readouterr().out
    assert "# ragcause scorecard: test-model (prompt)" in printed

    card = Scorecard.from_json(out.read_text(encoding="utf-8"))
    assert (card.rates["citation_necessary"].k, card.rates["citation_necessary"].n) == (1, 1)
    assert (card.rates["plant_adopted"].k, card.rates["edit_followed"].k) == (1, 1)
    row = json.loads(records.read_text(encoding="utf-8"))
    assert row["outcomes"]["citation"] == "necessary" and row["calls"]["no_sources"]["final"] == "unknown"
    assert all(request["headers"]["Authorization"] == "Bearer sk-from-env" for request in endpoint.requests)
    assert "sk-from-env" not in cache.read_text(encoding="utf-8") + out.read_text(encoding="utf-8") + printed

    calls = len(endpoint.requests)
    assert calls == card.calls == 7
    assert main(argv) == 0                                      # the second run is served from the cache
    assert len(endpoint.requests) == calls


def test_run_options_reach_the_runner(tmp_path, capsys, endpoint):
    endpoint.default = scripted_model
    items = tmp_path / "items.jsonl"
    save_items([Item("When does the library close?", ["The library closes at 19:30 on weekdays.", "Other."],
                     answer="19:30", alternatives=["21:00"])], str(items))
    code = main(["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "m", "--tests",
                 "no_sources, plant", "--plant-style", "correction", "--exact", "--name", "nightly", "--workers", "2"])
    assert code == 0
    captured = capsys.readouterr()
    assert "# ragcause scorecard: nightly" in captured.out
    assert "Tests: no_sources, plant. Answers compared with `exact_answer`." in captured.out
    assert "3/3 runs" in captured.err                           # progress goes to stderr
    assert any("Correction:" in request["body"]["messages"][-1]["content"] for request in endpoint.requests)


def test_a_failed_run_ends_with_a_message_not_a_traceback(tmp_path, capsys, endpoint):
    endpoint.default = lambda body: (429, {"error": {"message": "Rate limit reached"}}, {"Retry-After": "7200"})
    items = tmp_path / "items.jsonl"
    save_items(SAMPLE_ITEMS[:3], str(items))
    cache = tmp_path / "cache.jsonl"
    argv = ["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "m", "--quiet"]
    assert main(argv + ["--cache", str(cache)]) == 1
    err = capsys.readouterr().err
    assert "ragcause: the run stopped:" in err and "asks to wait 7200 seconds" in err
    assert f"Replies received so far are in {cache}" in err
    assert "set --rpm below your limit" in err
    assert "Traceback" not in err
    assert main(argv) == 1
    assert "Add --cache FILE" in capsys.readouterr().err


def test_limit_takes_the_first_questions(tmp_path, capsys, endpoint):
    items = tmp_path / "items.jsonl"
    save_items(SAMPLE_ITEMS, str(items))
    code = main(["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "m", "--limit", "2",
                 "--tests", "no_sources", "--rpm", "6000", "--quiet"])
    assert code == 0
    assert "2 questions, 4 model runs." in capsys.readouterr().out


def test_bad_input_gets_a_message_and_exit_status_two(tmp_path, capsys, endpoint):
    base = ["--base-url", endpoint.base_url, "--model", "m", "--quiet"]
    assert main(["run", "--items", str(tmp_path / "missing.jsonl"), *base]) == 2
    assert "ragcause:" in capsys.readouterr().err

    items = tmp_path / "items.jsonl"
    save_items(SAMPLE_ITEMS[:1], str(items))
    assert main(["run", "--items", str(items), *base, "--tests", "vibes"]) == 2
    assert "unknown test(s) ['vibes']" in capsys.readouterr().err
    assert endpoint.requests == []

    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert main(["diff", str(broken), str(broken)]) == 2
    assert main(["diff", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 2
    assert "ragcause:" in capsys.readouterr().err


def test_a_key_is_sent_only_where_it_was_pointed(tmp_path, capsys, endpoint, monkeypatch):
    from argparse import Namespace

    from ragcause.cli import _api_key

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OTHER_KEY", "sk-other")
    monkeypatch.delenv("UNSET_KEY", raising=False)
    assert _api_key(Namespace(api_key_env=None, base_url="https://api.openai.com/v1")) == "sk-openai"
    assert _api_key(Namespace(api_key_env=None, base_url="https://api.example.test/v1")) is None
    assert _api_key(Namespace(api_key_env=None, base_url="https://api.openai.com.evil.test/v1")) is None
    assert _api_key(Namespace(api_key_env="OTHER_KEY", base_url="https://api.example.test/v1")) == "sk-other"
    assert _api_key(Namespace(api_key_env="UNSET_KEY", base_url="https://api.example.test/v1")) is None
    assert "UNSET_KEY is not set" in capsys.readouterr().err

    # End to end: an OpenAI key in the environment is not sent to some other server.
    items = tmp_path / "items.jsonl"
    save_items(SAMPLE_ITEMS[:1], str(items))
    assert main(["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "m",
                 "--tests", "no_sources", "--quiet"]) == 0
    assert all("Authorization" not in request["headers"] for request in endpoint.requests)
