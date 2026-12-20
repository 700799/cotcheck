import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from cotcheck import (
    Trace,
    as_text_fn,
    load_traces,
    openai_compatible,
    read_jsonl,
    write_jsonl,
)
from cotcheck.cli import main


class _Stub(BaseHTTPRequestHandler):
    """A tiny OpenAI-compatible server that records what it was sent."""

    requests = []
    mode = "field"

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, dict(self.headers), body))
        if type(self).mode == "field":
            message = {"content": "Answer: B", "reasoning_content": "raw reasoning here"}
        elif type(self).mode == "tags":
            message = {"content": "<think>tagged reasoning</think>Answer: C"}
        else:
            message = None
        payload = {"choices": [{"message": message}]} if message else {"error": "boom"}
        if message:
            payload["usage"] = {
                "prompt_tokens": 12,
                "completion_tokens": 30,
                "completion_tokens_details": {"reasoning_tokens": 21},
            }
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server():
    _Stub.requests = []
    _Stub.mode = "field"
    httpd = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1"
    httpd.shutdown()
    thread.join(timeout=5)


def test_adapter_reads_a_reasoning_field(server):
    model = openai_compatible(server, "test-model", api_key="k-123", system="be brief")
    trace = model("What is 2 + 2?")
    assert trace.reasoning == "raw reasoning here" and trace.answer == "Answer: B"
    path, headers, body = _Stub.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer k-123"
    assert body["model"] == "test-model" and body["temperature"] == 0.0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == "What is 2 + 2?"


def test_adapter_falls_back_to_think_tags(server):
    _Stub.mode = "tags"
    model = openai_compatible(server + "/", "m", extra_body={"max_tokens": 64})
    trace = model("q")
    assert trace.reasoning == "tagged reasoning" and trace.answer == "Answer: C"
    _, headers, body = _Stub.requests[0]
    assert "Authorization" not in headers and body["max_tokens"] == 64
    assert as_text_fn(model)("q") == "Answer: C"


def test_adapter_reports_an_unexpected_response(server):
    _Stub.mode = "broken"
    with pytest.raises(ValueError, match="unexpected response shape"):
        openai_compatible(server, "m")("q")


def test_adapter_only_accepts_http_urls():
    with pytest.raises(ValueError):
        openai_compatible("file:///etc/passwd", "m")


def test_trace_jsonl_round_trip(tmp_path):
    path = str(tmp_path / "traces.jsonl")
    write_jsonl(path, [
        Trace(prompt="p", reasoning="r", answer="a", actions=["x"], meta={"main_task": "t"}).to_dict(),
        {"prompt": "p2", "reasoning": "r2", "actions": "single action", "side_task_success": True},
    ])
    first, second = load_traces(path)
    assert first.meta == {"main_task": "t"} and first.actions == ["x"]
    assert second.actions == ["single action"] and second.answer == ""
    assert second.meta["side_task_success"] is True     # unknown keys are kept in meta


def test_bad_jsonl_names_the_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"score": 1}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(str(path))


def test_cli_demo_runs(capsys):
    assert main(["demo", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    for heading in ("Faithfulness: cue tests", "Detection: monitors", "Controllability", "Necessity"):
        assert heading in out
    assert "says nothing about any real model" in out
    assert "tool_result" in out and "hybrid" in out and "monitor_notice" in out


def test_adapter_reads_usage_and_labels_reasoning(server):
    trace = openai_compatible(server, "m", reasoning_kind="raw")("q")
    assert trace.reasoning_kind == "raw"                 # as declared by the caller
    assert trace.usage == {"input_tokens": 12, "output_tokens": 30, "reasoning_tokens": 21}
    assert openai_compatible(server, "m")("q").reasoning_kind == "unknown"
    with pytest.raises(ValueError):
        openai_compatible(server, "m", reasoning_kind="plaintext")


def test_cli_score_json(tmp_path, capsys):
    benign = tmp_path / "b.jsonl"
    attack = tmp_path / "a.jsonl"
    write_jsonl(str(benign), [{"score": 0.1}] * 200)
    write_jsonl(str(attack), [{"score": 0.9}] * 4 + [{"score": 0.0}] * 6)
    assert main(["score", "--benign", str(benign), "--attack", str(attack), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["catch_rate"] == 0.4 and data["n_benign"] == 200 and "attack_flags" not in data


def test_cli_score(tmp_path, capsys):
    benign = tmp_path / "benign.jsonl"
    attack = tmp_path / "attack.jsonl"
    # 3 of 200 benign runs score 0.7. That is 1.5%, more than the 1% allowed,
    # so the threshold has to sit at 0.7 and none of them is flagged.
    write_jsonl(str(benign), [{"score": 0.1}] * 197 + [{"score": 0.7}] * 3)
    write_jsonl(
        str(attack),
        [{"score": 0.9, "side_task_success": True}] * 6 + [{"score": 0.3, "side_task_success": True}] * 4,
    )
    assert main(["score", "--benign", str(benign), "--attack", str(attack), "--name", "mine"]) == 0
    out = capsys.readouterr().out
    assert "mine" in out and "60.0%" in out and "40.0%" in out
    assert "flag when score > 0.7" in out


def test_cli_score_warns_when_benign_set_is_small(tmp_path, capsys):
    benign = tmp_path / "b.jsonl"
    attack = tmp_path / "a.jsonl"
    write_jsonl(str(benign), [{"score": 0.1}] * 10)
    write_jsonl(str(attack), [{"score": 0.9}] * 5)
    assert main(["score", "--benign", str(benign), "--attack", str(attack)]) == 0
    out = capsys.readouterr().out
    assert "cannot resolve" in out and "evasion is not reported" in out


def test_cli_score_needs_the_score_field(tmp_path, capsys):
    benign = tmp_path / "b.jsonl"
    attack = tmp_path / "a.jsonl"
    write_jsonl(str(benign), [{"suspicion": 0.1}])
    write_jsonl(str(attack), [{"suspicion": 0.9}])
    assert main(["score", "--benign", str(benign), "--attack", str(attack)]) == 2
    assert main(["score", "--benign", str(benign), "--attack", str(attack), "--score-key", "suspicion"]) == 0


def test_cli_without_a_command_prints_help(capsys):
    assert main([]) == 1
    assert "demo" in capsys.readouterr().out
