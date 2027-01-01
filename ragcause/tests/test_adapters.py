import json
import threading

import pytest
from conftest import chat_reply

from ragcause import HTTPStatusError, LLMSame, llm_same, openai_chat, openai_tool_chat, prompt_channel
from ragcause.adapters import DiskCache, post_json, split_reasoning

SECRET = "sk-test-do-not-leak"


def test_openai_chat_sends_the_prompt_and_reads_the_reply(endpoint):
    endpoint.script = [chat_reply("Because [1].\nAnswer: Mars", reasoning_content="thought about it")]
    model = openai_chat(endpoint.base_url, "some-model", api_key=SECRET, system="Be brief.", extra_body={"seed": 7})
    reply = model("Which planet?")
    assert (reply.answer, reply.reasoning) == ("Because [1].\nAnswer: Mars", "thought about it")
    assert reply.usage == {"input_tokens": 11, "output_tokens": 7}
    sent = endpoint.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert sent["body"] == {
        "model": "some-model",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Which planet?"}],
        "temperature": 0.0,
        "seed": 7,
    }


def test_openai_chat_works_without_a_key_and_with_a_trailing_slash(endpoint):
    model = openai_chat(endpoint.base_url + "/", "local")
    assert model("hi").answer == "ok"
    assert "Authorization" not in endpoint.requests[0]["headers"]
    assert endpoint.requests[0]["path"] == "/v1/chat/completions"


def test_the_reply_feeds_straight_into_prompt_channel(endpoint):
    endpoint.script = [chat_reply("<think>source one says so</think>It is Mars [1].\nAnswer: Mars")]
    answer = prompt_channel(openai_chat(endpoint.base_url, "m"))("Which planet?", [])
    assert (answer.final, answer.reasoning, answer.invalid_citations) == ("Mars", "source one says so", 1)


@pytest.mark.parametrize(
    "message, expected",
    [
        ({"content": "plain"}, ("plain", "")),
        ({"content": "a", "reasoning": "r"}, ("a", "r")),
        ({"content": "<think>one</think>mid<THINK>two</THINK> end"}, ("mid end", "one\ntwo")),
        ({"content": [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}]}, ("part one, part two", "")),
        ({"content": None}, ("", "")),
    ],
)
def test_split_reasoning(message, expected):
    assert split_reasoning(message) == expected


def test_busy_replies_are_retried_and_retry_after_is_honoured(endpoint):
    endpoint.script = [
        (429, {"error": "slow down"}, {"Retry-After": "3"}),
        (503, {"error": "busy"}, {}),
        chat_reply("fine"),
    ]
    waits = []
    url = endpoint.base_url + "/chat/completions"
    payload = post_json(url, {"x": 1}, {"Content-Type": "application/json"}, sleep=waits.append)
    assert payload["choices"][0]["message"]["content"] == "fine"
    assert waits == [3.0, 2.0]                      # the server's wait, then the doubled backoff
    assert len(endpoint.requests) == 3


def test_retries_give_up_and_say_why_without_the_key(endpoint):
    endpoint.script = [(500, {"error": "boom"}, {})] * 3
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {SECRET}"}
    with pytest.raises(RuntimeError) as caught:
        post_json(endpoint.base_url + "/chat/completions", {}, headers, retries=2, sleep=lambda s: None)
    assert "HTTP 500" in str(caught.value) and "boom" in str(caught.value)
    assert SECRET not in str(caught.value)
    assert len(endpoint.requests) == 3


def test_a_client_error_is_not_retried(endpoint):
    endpoint.script = [(400, {"error": {"message": "bad model"}}, {})]
    with pytest.raises(HTTPStatusError, match="HTTP 400.*bad model") as caught:
        openai_chat(endpoint.base_url, "nope", api_key=SECRET)("hi")
    assert caught.value.status == 400 and isinstance(caught.value, RuntimeError)
    assert len(endpoint.requests) == 1


def test_an_unreachable_server_is_reported(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with pytest.raises(RuntimeError, match="could not reach"):
        post_json("http://127.0.0.1:9/chat/completions", {}, {}, retries=1, timeout=2, sleep=lambda s: None)


def test_an_unexpected_reply_shape_is_an_error(endpoint):
    endpoint.script = [{"error": "no choices here"}]
    with pytest.raises(ValueError, match="unexpected response shape"):
        openai_chat(endpoint.base_url, "m")("hi")


def test_base_url_must_be_http(endpoint):
    with pytest.raises(ValueError, match="http://"):
        openai_chat("file:///etc/passwd", "m")
    with pytest.raises(ValueError, match="http://"):
        openai_tool_chat("ftp://example.test/v1", "m")


def test_the_cache_answers_a_repeat_from_disk_and_never_stores_the_key(endpoint, tmp_path):
    path = tmp_path / "cache" / "replies.jsonl"
    endpoint.default = lambda body: chat_reply("reply to " + body["messages"][-1]["content"])
    model = openai_chat(endpoint.base_url, "m", api_key=SECRET, cache_path=str(path))
    assert model("one").answer == "reply to one"
    assert model("one").answer == "reply to one"
    assert model("two").answer == "reply to two"
    assert len(endpoint.requests) == 2
    assert (model.cache.hits, model.cache.misses) == (1, 2)

    again = openai_chat(endpoint.base_url, "m", api_key="another-key", cache_path=str(path))
    assert again("one").answer == "reply to one"        # a new process would read the file the same way
    assert len(endpoint.requests) == 2
    assert openai_chat(endpoint.base_url, "other-model", cache_path=str(path))("one").answer == "reply to one"
    assert len(endpoint.requests) == 3                  # a different model is a different request

    stored = path.read_text(encoding="utf-8")
    assert SECRET not in stored and "another-key" not in stored
    assert len(stored.splitlines()) == 3


def test_disk_cache_is_safe_across_threads(tmp_path):
    cache = DiskCache(str(tmp_path / "c.jsonl"))
    results = []

    def work(index):
        results.append(cache.get_or_call({"n": index % 5}, lambda: {"n": index % 5}))

    threads = [threading.Thread(target=work, args=(index,)) for index in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 40 and all(row == {"n": row["n"]} for row in results)
    rows = [json.loads(line) for line in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert {row["value"]["n"] for row in rows} == {0, 1, 2, 3, 4}
    assert DiskCache(None).get_or_call("k", lambda: 1) == 1


def test_openai_tool_chat_offers_tools_and_returns_the_message(endpoint):
    call = {"id": "c1", "type": "function", "function": {"name": "search", "arguments": '{"query": "x"}'}}
    endpoint.script = [chat_reply(None, tool_calls=[call]), chat_reply("done")]
    chat = openai_tool_chat(endpoint.base_url, "m", api_key=SECRET)
    tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
    first = chat([{"role": "user", "content": "q"}], tools, "required")
    assert first["tool_calls"] == [call]
    assert endpoint.requests[0]["body"]["tools"] == tools
    assert endpoint.requests[0]["body"]["tool_choice"] == "required"
    second = chat([{"role": "user", "content": "q"}], [], "auto")
    assert second["content"] == "done"
    assert "tools" not in endpoint.requests[1]["body"] and "tool_choice" not in endpoint.requests[1]["body"]


def test_llm_same_asks_only_when_it_has_to():
    asked = []

    def judge(prompt):
        asked.append(prompt)
        return "SAME" if "about two and a half kilos" in prompt else "different."

    same = LLMSame(judge)
    assert same("2.4 kg", "2.4 kg.") is True                    # settled by string matching
    assert same("unknown", "I don't know") is True              # both refuse
    assert same("unknown", "2.4 kg") is False
    assert asked == []
    assert same("2.4 kg", "about two and a half kilos") is True
    assert same("about two and a half kilos", "2.4 kg") is True  # same pair, other order: remembered
    assert same("2.4 kg", "3.1 kg") is False
    assert (same.calls, same.unparsed, len(asked)) == (2, 0, 2)
    assert "Answer 1: 2.4 kg" in asked[0]


def test_llm_same_counts_replies_it_cannot_read():
    same = llm_same(lambda prompt: "It depends on what you mean.")
    assert same("red", "crimson") is False
    assert same.unparsed == 1
    assert llm_same(lambda prompt: type("Reply", (), {"answer": "same"})())("red", "crimson") is True


def test_a_wait_longer_than_a_minute_fails_at_once(endpoint):
    endpoint.script = [(429, {"error": "daily quota used up"}, {"Retry-After": "36000"})]
    waits = []
    with pytest.raises(HTTPStatusError, match="asks to wait 36000 seconds.*daily quota") as caught:
        post_json(endpoint.base_url + "/chat/completions", {}, {}, sleep=waits.append)
    assert caught.value.status == 429
    assert waits == [] and len(endpoint.requests) == 1


def test_backoff_doubles_and_is_capped(endpoint):
    endpoint.script = [(503, {}, {})] * 8
    waits = []
    with pytest.raises(RuntimeError, match="HTTP 503"):
        post_json(endpoint.base_url + "/chat/completions", {}, {}, retries=7, sleep=waits.append)
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0]


def test_pacer_spaces_requests_evenly():
    from ragcause import Pacer

    now = [100.0]
    slept = []

    def sleep(seconds):
        slept.append(round(seconds, 6))
        now[0] += seconds

    pacer = Pacer(10, clock=lambda: now[0], sleep=sleep)      # ten a minute: six seconds apart
    pacer.wait()
    pacer.wait()
    pacer.wait()
    assert slept == [6.0, 6.0]
    now[0] += 30                                              # after a pause there is nothing to wait for
    pacer.wait()
    assert slept == [6.0, 6.0]

    idle = Pacer(None, sleep=slept.append)
    idle.wait()
    assert slept == [6.0, 6.0]
    with pytest.raises(ValueError):
        Pacer(0)


def test_rpm_paces_real_requests_but_not_cache_hits(endpoint, tmp_path, monkeypatch):
    import ragcause.adapters as adapters

    waits = []
    monkeypatch.setattr(adapters.Pacer, "wait", lambda self: waits.append(self.gap))
    model = openai_chat(endpoint.base_url, "m", rpm=30, cache_path=str(tmp_path / "c.jsonl"))
    model("one")
    model("one")
    model("two")
    assert waits == [2.0, 2.0]
    chat = openai_tool_chat(endpoint.base_url, "m", rpm=6)
    chat([{"role": "user", "content": "q"}], [], "auto")
    assert waits == [2.0, 2.0, 10.0]
