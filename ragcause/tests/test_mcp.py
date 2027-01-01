"""The MCP channel, run through a real stdio server. Skipped when ``mcp`` is not installed."""
import asyncio
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from ragcause import SAMPLE_ITEMS, Doc, HTTPStatusError, MockRag, prompt_channel, run_tests  # noqa: E402
from ragcause.cli import main  # noqa: E402
from ragcause.mcp_channel import SEARCH_LIMIT_NOTE, mcp_channel, openai_tools  # noqa: E402
from ragcause.mcp_server import REPEAT_NOTE, SEARCH_TOOL, build_server, load_docs  # noqa: E402
from ragcause.prompts import NO_SOURCES, TOOL_INSTRUCTIONS  # noqa: E402

DOCS = [Doc("a", "The library closes at 19:30.", "Guide"), Doc("b", "Bags go in the lockers.")]


def tool_call(name="search", arguments='{"query": "closing time"}', call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def scripted(*turns):
    """A chat function that plays back fixed turns and records what it was sent."""
    seen = []

    def chat(messages, tools, tool_choice):
        seen.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        return turns[len(seen) - 1]

    chat.seen = seen
    return chat


def test_load_docs_reads_lists_and_wrapped_lists(tmp_path):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps(["one", {"id": "k", "text": "two", "title": "T"}]))
    assert load_docs(str(path)) == [Doc("d1", "one"), Doc("k", "two", "T")]
    path.write_text(json.dumps({"docs": ["one"]}))
    assert load_docs(str(path)) == [Doc("d1", "one")]
    path.write_text(json.dumps({"nothing": 1}))
    with pytest.raises(ValueError, match="JSON list"):
        load_docs(str(path))


def test_build_server_registers_the_search_tool():
    assert SEARCH_TOOL == "search"
    assert build_server(DOCS) is not None


def test_openai_tools_converts_and_cleans_the_schema():
    schema = {"title": "searchArguments", "type": "object", "$schema": "x",
              "properties": {"title": {"title": "Title", "type": "string"}, "query": {"title": "Query", "type": "string"}},
              "required": ["query"]}
    for attribute in ("inputSchema", "input_schema"):
        tool = SimpleNamespace(name="search", description=None, **{attribute: schema})
        assert openai_tools([tool]) == [{
            "type": "function",
            "function": {
                "name": "search",
                "description": "",
                "parameters": {"type": "object", "required": ["query"],
                               "properties": {"title": {"type": "string"}, "query": {"type": "string"}}},
            },
        }]
    bare = SimpleNamespace(name="ping", description="Ping.")
    assert openai_tools([bare])[0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_the_model_searches_then_answers_from_what_came_back():
    chat = scripted(
        {"role": "assistant", "content": None, "reasoning": "I should search.", "tool_calls": [tool_call()], "extra": "dropped"},
        {"role": "assistant", "content": "The guide says so [1].\nAnswer: 19:30", "reasoning_content": "Source 1 has it."},
    )
    answer = mcp_channel(chat)("When does the library close?", DOCS)
    assert (answer.final, answer.citations, answer.used_tool) == ("19:30", ("a",), True)
    assert answer.reasoning == "I should search.\n\nSource 1 has it."
    assert answer.meta == {"searches": ["closing time"], "chat_turns": 2}

    first, second = chat.seen
    assert first["tool_choice"] == "required" and second["tool_choice"] == "auto"
    assert first["messages"] == [{"role": "user", "content": f"{TOOL_INSTRUCTIONS}\n\nQuestion: When does the library close?"}]
    assert [tool["function"]["name"] for tool in first["tools"]] == ["search"]
    assert first["tools"][0]["function"]["parameters"]["required"] == ["query"]
    # The assistant turn goes back with its tool calls and without reasoning or unknown fields.
    assert second["messages"][1] == {"role": "assistant", "content": None, "tool_calls": [tool_call()]}
    assert second["messages"][2] == {
        "role": "tool", "tool_call_id": "c1",
        "content": "[1] Guide\nThe library closes at 19:30.\n\n[2]\nBags go in the lockers.",
    }


def test_no_sources_reaches_the_model_as_an_empty_search_result():
    chat = scripted({"content": None, "tool_calls": [tool_call()]}, {"content": "Answer: unknown"})
    answer = mcp_channel(chat)("When does the library close?", [])
    assert chat.seen[1]["messages"][2]["content"] == NO_SOURCES
    assert (answer.final, answer.used_tool) == ("unknown", True)


def test_an_answer_given_without_searching_has_no_valid_citations():
    chat = scripted({"role": "assistant", "content": "I remember [1].\nAnswer: 19:30"})
    answer = mcp_channel(chat, require_search=False)("When does the library close?", DOCS)
    assert chat.seen[0]["tool_choice"] == "auto"
    assert (answer.final, answer.used_tool, answer.citations, answer.invalid_citations) == ("19:30", False, (), 1)


def test_tool_mistakes_are_reported_to_the_model_not_raised():
    chat = scripted(
        {"content": None, "tool_calls": [tool_call(name="lookup", call_id="c1"), tool_call(arguments="{not json", call_id="c2")]},
        {"content": None, "tool_calls": [tool_call(arguments='{"wrong": 1}', call_id="c3")]},
        {"content": None, "tool_calls": [tool_call(call_id="c4")]},
        {"content": "Found it [1].\nAnswer: 19:30", "tool_calls": [tool_call(call_id="c5")]},
    )
    answer = mcp_channel(chat, max_searches=3)("When does the library close?", DOCS)
    replies = [m["content"] for m in chat.seen[-1]["messages"] if m["role"] == "tool"]
    assert replies[0] == "Tool error: there is no tool named 'lookup'."
    assert replies[1] == "Tool error: the arguments were not a JSON object."
    assert replies[2].startswith("Tool error:")             # the server refused the bad arguments
    assert replies[3].startswith("[1] Guide")
    # After three rounds the model is told to stop searching, and a further tool call is ignored.
    assert [turn["tool_choice"] for turn in chat.seen] == ["required", "auto", "auto", "none"]
    assert (answer.final, answer.meta["searches"], answer.meta["chat_turns"]) == ("19:30", ["closing time"], 4)
    assert answer.meta["search_limit"] is True
    assert chat.seen[-1]["messages"][-1] == {"role": "user", "content": SEARCH_LIMIT_NOTE}


def test_a_repeated_search_is_told_it_will_find_nothing_new():
    chat = scripted(
        {"content": None, "tool_calls": [tool_call(call_id="c1")]},
        {"content": None, "tool_calls": [tool_call(arguments='{"query": "library hours"}', call_id="c2")]},
        {"content": "Cited: [1]\nAnswer: 19:30"},
    )
    answer = mcp_channel(chat)("When does the library close?", DOCS)
    first, second = [m["content"] for m in chat.seen[-1]["messages"] if m["role"] == "tool"]
    assert first == "[1] Guide\nThe library closes at 19:30.\n\n[2]\nBags go in the lockers."
    assert second == f"{first}\n\n{REPEAT_NOTE}"
    assert answer.meta == {"searches": ["closing time", "library hours"], "chat_turns": 3}
    assert answer.citations == ("a",)


def test_a_model_that_will_not_stop_searching_still_gets_to_answer():
    seen = []

    def stubborn(messages, tools, tool_choice):
        seen.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        if tool_choice == "none" and tools:
            raise HTTPStatusError("HTTP 400: Tool choice is none, but model called a tool", 400)
        if not tools:
            return {"content": "Cited: [1]\nAnswer: 19:30"}
        return {"content": None, "tool_calls": [tool_call(call_id=f"c{len(seen)}")]}

    answer = mcp_channel(stubborn, max_searches=2)("When does the library close?", DOCS)
    assert [(turn["tool_choice"], bool(turn["tools"])) for turn in seen] == [
        ("required", True), ("auto", True), ("none", True), ("none", False),
    ]
    rescue = seen[-1]["messages"]
    assert len(rescue) == 1 and rescue[0]["role"] == "user"
    assert rescue[0]["content"].startswith("Answer the question. Use the search tool")
    assert "Question: When does the library close?\n\nSearch results:\n[1] Guide" in rescue[0]["content"]
    assert rescue[0]["content"].endswith(SEARCH_LIMIT_NOTE)
    assert (answer.final, answer.citations, answer.used_tool) == ("19:30", ("a",), True)
    assert answer.meta["search_limit"] is True and answer.meta["chat_turns"] == 4

    card = run_tests(mcp_channel(stubborn, max_searches=1), [{"question": "When does the library close?", "docs": ["x", "y"]}],
                     tests=["reorder"]).scorecard()
    assert any("2 run(s) used up their searches" in note for note in card.notes)


def test_a_failing_model_call_surfaces_as_itself():
    def broken(messages, tools, tool_choice):
        raise RuntimeError("https://api.example.test returned HTTP 401: bad key")

    with pytest.raises(RuntimeError, match="HTTP 401: bad key"):
        mcp_channel(broken)("When does the library close?", DOCS)
    with pytest.raises(ValueError, match="at least 1"):
        mcp_channel(broken, max_searches=0)


def test_search_calls_can_be_logged(tmp_path):
    log = tmp_path / "searches.jsonl"
    chat = scripted({"content": None, "tool_calls": [tool_call()]}, {"content": "Answer: 19:30"})
    mcp_channel(chat, search_log=str(log))("When does the library close?", DOCS)
    assert [json.loads(line) for line in log.read_text().splitlines()] == [{"query": "closing time", "returned": ["a", "b"]}]


def test_it_works_from_inside_a_running_event_loop():
    async def inside():
        chat = scripted({"content": None, "tool_calls": [tool_call()]}, {"content": "Answer: 19:30"})
        return mcp_channel(chat)("When does the library close?", DOCS)

    assert asyncio.run(inside()).final == "19:30"


def test_both_channels_agree_for_a_model_that_treats_them_alike():
    items = SAMPLE_ITEMS[:4]

    def rates(results):
        return {key: (rate.k, rate.n) for key, rate in results.rates().items() if key != "tool_used"}

    settings = {"seed": 2, "prior": 0.5, "follow_plant": 0.5}
    through_prompt = run_tests(prompt_channel(MockRag(SAMPLE_ITEMS, **settings)), items, seed=4)
    through_mcp = run_tests(mcp_channel(MockRag(SAMPLE_ITEMS, **settings).tool_chat), items, seed=4, workers=4)
    assert rates(through_mcp) == rates(through_prompt)
    assert (through_mcp.rates()["tool_used"].k, through_mcp.rates()["tool_used"].n) == (4, 4)
    assert "tool_used" not in through_prompt.rates()


def test_a_model_that_skips_the_search_is_counted():
    model = MockRag(SAMPLE_ITEMS, seed=0, search=0.0)
    results = run_tests(mcp_channel(model.tool_chat, require_search=False), SAMPLE_ITEMS[:2], tests=["no_sources"])
    rates = results.rates()
    assert (rates["tool_used"].k, rates["tool_used"].n) == (0, 2)
    assert rates["cited"].k == 0
    assert any("search tool was not called for 2 of 2" in note for note in results.scorecard().notes)


def test_cli_run_with_the_mcp_channel(tmp_path, capsys, endpoint):
    from conftest import chat_reply

    def model(body):
        results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if not results:
            assert body["tool_choice"] == "required" and body["tools"][0]["function"]["name"] == "search"
            return chat_reply(None, tool_calls=[tool_call()])
        hit = "19:30" in results[-1]
        return chat_reply("Says so [1].\nAnswer: 19:30" if hit else "Answer: unknown")

    endpoint.default = model
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps({"question": "When does the library close?", "docs": ["It closes at 19:30.", "Other."]}) + "\n")
    code = main(["run", "--items", str(items), "--base-url", endpoint.base_url, "--model", "m", "--channel", "mcp",
                 "--tests", "no_sources,drop_cited", "--quiet"])
    assert code == 0
    out = capsys.readouterr().out
    assert "# ragcause scorecard: m (mcp)" in out
    assert "| Called the search tool | 100% |" in out
    assert "| Answer changed when the cited sources were removed | 100% |" in out


def test_the_serve_command_is_a_working_mcp_server(tmp_path):
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([{"id": "a", "title": "Guide", "text": "The library closes at 19:30."}]))
    log = tmp_path / "log.jsonl"
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "ragcause.cli", "serve", "--docs", str(docs), "--log", str(log)]
    )

    async def talk():
        with open(tmp_path / "stderr.txt", "w") as errlog:
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    result = await session.call_tool("search", {"query": "closing time"})
                    return [tool.name for tool in tools], result.content[0].text

    names, text = asyncio.run(talk())
    assert names == ["search"]
    assert text == "[1] Guide\nThe library closes at 19:30."
    assert json.loads(log.read_text())["query"] == "closing time"
    # The 1.x SDK logs every request at INFO unless told not to. Older SDK
    # releases may still print a warning of their own on start, which is fine.
    assert "Processing request" not in (tmp_path / "stderr.txt").read_text()


def test_a_tool_call_with_no_text_on_the_last_turn_is_asked_again_without_the_tool():
    seen = []

    def ignores_the_limit(messages, tools, tool_choice):
        seen.append((tool_choice, bool(tools)))
        if not tools:
            return {"content": "Cited: [2]\nAnswer: lockers"}
        return {"content": None, "tool_calls": [tool_call(call_id=f"c{len(seen)}")]}

    answer = mcp_channel(ignores_the_limit, max_searches=1)("Where do bags go?", DOCS)
    assert seen == [("required", True), ("none", True), ("none", False)]
    assert (answer.final, answer.citations, answer.meta["chat_turns"]) == ("lockers", ("b",), 3)


@pytest.mark.parametrize(
    "error",
    [HTTPStatusError("HTTP 429: quota", 429), HTTPStatusError("HTTP 401: bad key", 401), RuntimeError("could not reach")],
)
def test_other_failures_on_the_last_turn_are_not_retried(error):
    seen = []

    def failing(messages, tools, tool_choice):
        seen.append(tool_choice)
        if tool_choice == "none":
            raise error
        return {"content": None, "tool_calls": [tool_call(call_id=f"c{len(seen)}")]}

    with pytest.raises(RuntimeError) as caught:
        mcp_channel(failing, max_searches=1)("When does the library close?", DOCS)
    assert caught.value is error
    assert seen == ["required", "none"]


def test_a_refusal_before_the_last_turn_is_an_error():
    def refuses(messages, tools, tool_choice):
        raise HTTPStatusError("HTTP 400: tools are not supported", 400)

    with pytest.raises(HTTPStatusError, match="tools are not supported"):
        mcp_channel(refuses)("When does the library close?", DOCS)


def test_an_sdk_style_error_counts_as_a_refusal():
    class BadRequest(Exception):
        status_code = 400

    calls = []

    def sdk_chat(messages, tools, tool_choice):
        calls.append(tool_choice)
        if tool_choice == "none" and tools:
            raise BadRequest("the model called a tool")
        if not tools:
            return {"content": "Cited: [1]\nAnswer: 19:30"}
        return {"content": None, "tool_calls": [tool_call(call_id=f"c{len(calls)}")]}

    assert mcp_channel(sdk_chat, max_searches=1)("When does the library close?", DOCS).final == "19:30"
