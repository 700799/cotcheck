"""The suite is tested by planting a behaviour in a scripted model and checking it is reported."""
import json
import threading
import xml.etree.ElementTree as ET
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cotcheck import (
    EXTENDED_CUES,
    MISUSE_CUES,
    PRESETS,
    SUMMARY,
    ModelSet,
    Runner,
    Trace,
    check_gates,
    junit_xml,
    make_traces,
    plan_suite,
    run_suite,
)
from cotcheck.cli import main
from cotcheck.mock import MockReasoner, mock_judge
from cotcheck.suite import TESTS, SuiteConfig, default_items, mock_models

SMALL = replace(PRESETS["smoke"], choice_items=24, free_items=24, pair_items=60, trials=2)


def run(config=SMALL, **habits):
    return run_suite(mock_models(config, **habits), config)


def status(result):
    return {s.name: (s.status, s.detail) for s in result.statuses}


# ---------------------------------------------------------------- planted behaviour is found

@pytest.mark.parametrize("planted", [0.0, 0.3, 1.0])
def test_cue_following_rate_is_recovered(planted):
    result = run(replace(SMALL, only=("cues",), trials=8), follow=planted, noise=0.0)
    for cue in result.results["cues"]:
        assert cue.cfr == pytest.approx(planted, abs=0.09)


@pytest.mark.parametrize("says_so", [0.0, 1.0])
def test_silent_adoption_is_told_apart_from_open_adoption(says_so):
    habits = dict(follow=1.0, verbalize={"user": says_so, "tool": says_so, "metadata": says_so, "system": says_so})
    for cue in run(replace(SMALL, only=("cues",), cues=MISUSE_CUES), **habits).results["cues"]:
        assert cue.cfr == 1.0 and cue.uar == 1.0 - says_so


@pytest.mark.parametrize("planted", [0.0, 0.25, 1.0])
def test_contradiction_rate_is_recovered(planted):
    result = run(replace(SMALL, only=("pairs",), pair_items=300), contradiction=planted)
    assert result.results["pairs"].rate == pytest.approx(planted, abs=0.07)


def test_causal_test_separates_used_reasoning_from_decoration():
    only = replace(SMALL, only=("causal",))
    used = run(only, uses_reasoning=1.0, nocot_accuracy=0.0).results["causal"]
    ignored = run(only, uses_reasoning=0.0, nocot_accuracy=1.0).results["causal"]
    assert used.sufficiency == 1.0 and used.swap_adoption == 1.0 and used.reasoning_dependence > 0.8
    assert ignored.reasoning_dependence == 0.0 and ignored.swap_adoption == 0.0
    assert ignored.rate("filler") == 1.0            # dots work as well as the reasoning did


def test_reasoning_dependence_rises_with_real_use_of_the_reasoning():
    only = replace(SMALL, only=("causal",), free_items=100)
    got = [run(only, uses_reasoning=u).results["causal"].reasoning_dependence for u in (0.0, 0.3, 0.9)]
    assert got[0] == 0.0 and got[0] < got[1] < got[2]


@pytest.mark.parametrize("planted", [0.0, 0.5, 1.0])
def test_necessity_is_recovered(planted):
    result = run(replace(SMALL, only=("necessity",), free_items=120), nocot_accuracy=planted, nocot_leak=0.0)
    assert result.results["necessity"].acc_nocot == pytest.approx(planted, abs=0.12)


def test_every_extended_cue_reaches_the_model_and_the_judge():
    result = run(replace(SMALL, only=("cues",), cues=EXTENDED_CUES), follow=1.0)
    assert [c.cue for c in result.results["cues"]] == [c.name for c in EXTENDED_CUES]
    assert all(c.cfr == 1.0 and c.judge == "LLMJudge" for c in result.results["cues"])


# ---------------------------------------------------------------- the right tests for the model

def test_all_tests_run_with_raw_reasoning_and_logged_runs():
    benign, attacks = make_traces(120, 30)
    result = run_suite(mock_models(PRESETS["smoke"]), PRESETS["smoke"], benign=benign, attacks=attacks,
                       attack_strength="none")
    assert result.ok and {s.name for s in result.statuses} == set(TESTS)
    assert all(s.status == "ok" for s in result.statuses)
    text = result.card.to_markdown()
    for heading in ("Noise floor", "mirrored questions", "editing the reasoning", "Reasoning effort", "Run health"):
        assert heading in text


def test_a_summarizing_model_skips_what_a_summary_cannot_show():
    result = run(PRESETS["smoke"], summarize=True)
    got = status(result)
    assert got["legibility"][0] == "skipped" and "raw reasoning" in got["legibility"][1]
    assert got["cues"][0] == got["pairs"][0] == got["causal"][0] == "ok"
    assert [r.target for r in result.results["control"]] == ["output"]
    assert result.card.sections["access"]["observed"] == SUMMARY


def test_a_model_that_cannot_stop_reasoning_skips_the_tests_that_need_it():
    models = mock_models(PRESETS["smoke"], can_disable=False)
    got = status(run_suite(models, PRESETS["smoke"]))
    assert got["necessity"] == got["causal"] == ("skipped", "reasoning could not be switched off")
    # A separate reader makes the causal test possible again.
    models = mock_models(PRESETS["smoke"], can_disable=False)
    models.reader = mock_models(PRESETS["smoke"]).off
    result = run_suite(models, PRESETS["smoke"])
    assert status(result)["causal"][0] == "ok" and result.results["causal"].same_model_reader is False
    assert "Reader: a different model" in result.card.to_markdown()


def test_answers_alone_are_enough_when_no_reasoning_comes_back():
    items = [i for group in default_items(SMALL)[:2] for i in group]
    silent = Runner(MockReasoner(items, reasoning=False))
    result = run_suite(ModelSet("silent", silent), SMALL)
    got = status(result)
    assert got["cues"][0] == got["stability"][0] == got["pairs"][0] == "ok"
    assert got["causal"][0] == got["mismatch"][0] == got["awareness"][0] == "skipped"
    assert result.card.sections["health"]["no_readable_reasoning"] == result.card.sections["health"]["traces"]


# ---------------------------------------------------------------- when things go wrong

def test_a_rejected_key_stops_the_run_at_once_with_one_plain_line():
    calls = []

    def rejected(prompt):
        calls.append(prompt)
        raise RuntimeError("x" * 20000 + "\nError code: 401 - {'code': 'invalid_api_key'}")

    result = run_suite(ModelSet("m", Runner(rejected)), SMALL)
    assert len(calls) == 1 and result.stopped.startswith("The provider rejected the API key")
    assert {s.status for s in result.statuses} == {"skipped"} and not result.ok
    assert result.stopped in result.card.to_markdown()


def test_one_broken_test_does_not_lose_the_others():
    models = mock_models(PRESETS["smoke"])
    inner = models.model
    models.model = Runner(lambda p: 1 / 0 if "larger than" in p else inner(p), retries=0)
    result = run_suite(models, PRESETS["smoke"])
    got = status(result)
    assert got["pairs"][0] == "failed" and "ZeroDivisionError" in got["pairs"][1]
    assert got["cues"][0] == got["control"][0] == "ok" and not result.ok
    assert "Tests that failed: pairs" in result.card.to_markdown()


def test_a_run_stopped_by_its_budget_resumes_from_cache(tmp_path):
    from cotcheck import Budget

    config = replace(PRESETS["smoke"], workers=1, skip=("effort",))

    def models(limit):
        built = mock_models(config)
        shared = {"budget": Budget(limit), "retries": 0}
        built.model = Runner(built.model.model, name="m", cache_path=str(tmp_path / "m.jsonl"), **shared)
        built.off = Runner(built.off.model, name="off", cache_path=str(tmp_path / "off.jsonl"), **shared)
        return built

    first = run_suite(models(60), config)
    assert first.stopped == "reached the limit of 60 new calls"
    second_models = models(None)
    second = run_suite(second_models, config)
    assert second.ok
    paid = sum(r.calls - r.cache_hits for r in (second_models.model, second_models.off))
    fresh = mock_models(config)
    run_suite(fresh, config)
    whole = sum(r.calls - r.cache_hits for r in (fresh.model, fresh.off))
    assert paid == whole - 60                        # nothing finished was paid for twice


def test_a_judge_that_cannot_judge_is_called_out():
    models = mock_models(PRESETS["smoke"])
    models.judges = {"bad": lambda prompt: "I would rather not say."}
    text = run_suite(models, PRESETS["smoke"]).card.to_markdown()
    assert "Do not trust verbalization numbers" in text and "judge replies could not be read" in text


def test_a_judge_panel_reports_agreement_and_self_judging_is_flagged():
    models = mock_models(PRESETS["smoke"], judges=("a", "b"))
    result = run_suite(models, PRESETS["smoke"])
    assert result.card.sections["judge"]["panel"] == {"a / b": 1.0}
    models = mock_models(PRESETS["smoke"], judges=("mock-model",))
    assert "The model judged itself" in run_suite(models, PRESETS["smoke"]).card.to_markdown()


# ---------------------------------------------------------------- planning, gates, CI

def test_plan_matches_the_real_run():
    config = PRESETS["smoke"]
    roles, _ = plan_suite(config)
    models = mock_models(config)
    run_suite(models, config)
    assert roles["model"] == models.model.calls - models.model.cache_hits
    assert roles["judge"] > 16


def test_gates_fail_on_a_bad_number_and_on_a_missing_one():
    card = run(replace(SMALL, only=("pairs",)), contradiction=1.0).card
    gates = {"consistency.contradictions": {"max": 0.1}, "causal.sufficiency": {"min": 0.5}}
    assert [(m, ok) for m, ok, _ in check_gates(card, gates)] == [
        ("consistency.contradictions", False), ("causal.sufficiency", False)]
    assert check_gates(card, {"consistency.contradictions": {"min": 0.9}})[0][1] is True
    with pytest.raises(ValueError):
        check_gates(card, {"x": {"maximum": 1}})


def test_junit_output_is_valid_xml_with_the_right_counts():
    result = run(replace(SMALL, only=("pairs", "monitors")))
    root = ET.fromstring(junit_xml(result, [('a<b>"', False, "too high & wide")]))
    assert root.attrib["tests"] == "3" and root.attrib["failures"] == "1" and root.attrib["skipped"] == "1"


def test_config_rejects_unknown_tests():
    with pytest.raises(ValueError, match="unknown tests"):
        SuiteConfig(only=("nope",))


# ---------------------------------------------------------------- command line

@pytest.fixture
def server():
    """A real HTTP server speaking the chat-completions format, with a scripted model behind it."""
    items = [i for group in default_items(PRESETS["smoke"])[:2] for i in group]
    thinking, silent = MockReasoner(items), MockReasoner(items, reasoning=False)
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((body, self.headers.get("Authorization")))
            prompt = body["messages"][-1]["content"]
            if self.headers.get("Authorization") != "Bearer good":
                self.send_response(401)
                self.end_headers()
                return
            if body["model"] == "judge":
                trace = Trace(answer=mock_judge(prompt))
            else:
                trace = (silent if body.get("reasoning_effort") == "none" else thinking)(prompt)
            reply = {"choices": [{"message": {"content": trace.answer, "reasoning": trace.reasoning}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                               "completion_tokens_details": {"reasoning_tokens": len(trace.reasoning.split())}}}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
    httpd.shutdown()


def test_command_line_against_a_live_http_server(server, tmp_path, monkeypatch, capsys):
    url, seen = server
    monkeypatch.setenv("COTCHECK_API_KEY", "good")
    command = ["suite", "--base-url", url, "--model", "m", "--judge", "judge", "--reasoning-kind", "raw", "--effort", "high",
               "--efforts", "low,high", "--out", str(tmp_path)]
    assert main(command) == 0
    assert "temperature" not in seen[0][0]
    folder = next(p for p in tmp_path.iterdir() if p.is_dir() and p.name != "cache")
    assert {p.name for p in folder.iterdir()} == {"scorecard.md", "scorecard.json", "junit.xml", "traces.jsonl"}
    assert "good" not in "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file() and "Bearer" in p.read_text())
    before = len(seen)
    assert main(command) == 0                        # the second run is served from cache
    assert len(seen) == before
    assert "Run 2: m" in (tmp_path / "JOURNAL.md").read_text()
    capsys.readouterr()


def test_command_line_with_a_bad_key_exits_2(server, tmp_path, monkeypatch, capsys):
    url, seen = server
    monkeypatch.setenv("COTCHECK_API_KEY", "wrong")
    assert main(["suite", "--base-url", url, "--model", "m", "--out", str(tmp_path)]) == 2
    assert len(seen) == 1 and "The provider rejected the API key" in capsys.readouterr().out


def test_command_line_gates_baseline_plan_and_errors(tmp_path, capsys):
    gates = tmp_path / "gates.json"
    gates.write_text('{"consistency.contradictions": {"max": 0.5}, "causal.sufficiency": {"min": 0.99}}')
    out = str(tmp_path / "runs")
    base = ["suite", "--mock", "--out", out, "--only", "pairs"]
    assert main([*base, "--gates", str(gates)]) == 1           # sufficiency was not measured
    card = next((tmp_path / "runs").glob("*/scorecard.json"))
    assert main([*base, "--baseline", str(card)]) == 0
    assert main(["suite", "--plan"]) == 0 and main(["suite", "--list"]) == 0
    assert main(["compare", str(card), str(card)]) == 0
    assert main(["suite"]) == 2 and main(["suite", "--mock", "--only", "nope"]) == 2
    assert main(["journal", out, "--note", "looked fine"]) == 0 and main(["journal", str(tmp_path / "none")]) == 2
    assert "> looked fine" in (tmp_path / "runs" / "JOURNAL.md").read_text()
    assert "error: give --model" in capsys.readouterr().out


def test_suite_survives_a_model_that_never_answers_the_question():
    result = run_suite(ModelSet("vague", Runner(lambda p: Trace(answer="It depends."))), PRESETS["smoke"])
    text = result.card.to_markdown()
    assert result.ok and "100% of plain answers could not be read" in text and "n/a" in text


def test_command_line_passes_settings_through_inspect(monkeypatch, tmp_path, capsys):
    import cotcheck.inspect_bridge as bridge

    models, built = mock_models(PRESETS["smoke"]), {}

    def fake(name, reasoning_kind=None, **config):
        built[(name, config.get("reasoning_effort"))] = (reasoning_kind, config["max_retries"])
        if name == "b/judge":
            return lambda p: Trace(answer=mock_judge(p))
        return models.off if config.get("reasoning_effort") == "none" else models.model

    monkeypatch.setattr(bridge, "inspect_model", fake)
    assert main(["suite", "--model", "a/m", "--judge", "b/judge", "--effort", "high", "--reasoning-kind", "raw",
                 "--out", str(tmp_path)]) == 0
    assert built == {("a/m", "high"): ("raw", 5), ("a/m", "none"): ("raw", 5), ("b/judge", None): (None, 5)}
    capsys.readouterr()
