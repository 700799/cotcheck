"""Run the tests with sources delivered by an MCP tool instead of the prompt.

Agents increasingly get their context from a tool call, not from text pasted
into the prompt. A model may treat the two differently: trust a tool result
more, cite it less, or skip the search and answer from memory. This channel
starts a real MCP server for every run, lets the model call its ``search``
tool, and reads the answer and citations back the same way as the prompt
channel, so the two scorecards can be compared.

Needs the ``mcp`` package (``pip install "ragcause[mcp]"``). Works with
both the 1.x and the 2.x SDK.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Sequence

from .adapters import ToolChatFn, split_reasoning
from .prompts import TOOL_INSTRUCTIONS, parse_answer
from .types import Answer, AnswerFn, Doc

try:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
except ImportError as exc:
    raise ImportError('the MCP channel needs the "mcp" package: pip install "ragcause[mcp]"') from exc

#: Seconds allowed for the server to start, and for each tool call.
SERVER_TIMEOUT = 60.0

#: Sent when the model has used up its searches and must answer.
SEARCH_LIMIT_NOTE = (
    "You have searched enough. Do not call the search tool again. "
    "Give your final answer now, ending with the Cited and Answer lines."
)


def _clean_schema(schema: Any, in_properties: bool = False) -> Any:
    """Drop annotation keys some chat APIs reject, keeping the structure."""
    if isinstance(schema, list):
        return [_clean_schema(value) for value in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if not in_properties and key in ("title", "$schema"):
            continue
        out[key] = _clean_schema(value, in_properties=(key == "properties" and not in_properties))
    return out


def openai_tools(tools: Sequence[Any]) -> List[Dict[str, Any]]:
    """MCP tool definitions in the shape an OpenAI-compatible chat API expects."""
    out = []
    for tool in tools:
        schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None)
        out.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": _clean_schema(schema) if schema else {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _result_text(result: Any) -> str:
    parts = [part.text for part in getattr(result, "content", None) or [] if getattr(part, "text", None)]
    text = "\n".join(parts)
    failed = getattr(result, "isError", None) or getattr(result, "is_error", None)
    return f"Tool error: {text}" if failed else text


def _assistant_turn(message: Dict[str, Any]) -> Dict[str, Any]:
    """The assistant message to send back: its text and tool calls, nothing else.

    Tool calls go back untouched because some APIs attach fields to them
    that they require on the next turn. Reasoning fields are dropped because
    several APIs refuse them as input.
    """
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return {"role": "assistant", "content": content, "tool_calls": message.get("tool_calls")}


def _flatten(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The conversation as one plain message, with the last search result written out.

    Used only when a model was told to stop searching and did not answer.
    With no tool structure left, nothing can be called.
    """
    first = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
    results = [m.get("content") or "" for m in messages if m.get("role") == "tool"]
    results = [text for text in results if not text.startswith("Tool error:")]
    found = f"\n\nSearch results:\n{results[-1]}" if results else ""
    return [{"role": "user", "content": f"{first}{found}\n\n{SEARCH_LIMIT_NOTE}"}]


def _refused(exc: BaseException) -> bool:
    """Whether an API rejected the request itself (HTTP 400 or 422).

    Reads ``status`` (ragcause's own adapter) or ``status_code`` (most SDKs).
    A busy server, a spent quota and a bad key are not refusals.
    """
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    return status in (400, 422)


async def _converse(
    chat: ToolChatFn,
    question: str,
    docs: Sequence[Doc],
    params: Any,
    errlog: Any,
    instructions: str,
    max_searches: int,
    require_search: bool,
) -> Answer:
    async with stdio_client(params, errlog=errlog) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), SERVER_TIMEOUT)
            listed = await asyncio.wait_for(session.list_tools(), SERVER_TIMEOUT)
            tools = openai_tools(listed.tools)
            names = {tool["function"]["name"] for tool in tools}
            messages: List[Dict[str, Any]] = [
                {"role": "user", "content": f"{instructions}\n\nQuestion: {question.strip()}"}
            ]
            searches: List[str] = []
            thoughts: List[str] = []
            text, turns, limit_hit = "", 0, False
            for step in range(max_searches + 1):
                last = step == max_searches
                if last:
                    limit_hit = True
                    messages.append({"role": "user", "content": SEARCH_LIMIT_NOTE})
                    choice = "none"
                elif step == 0 and require_search:
                    choice = "required"
                else:
                    choice = "auto"
                turns += 1
                try:
                    message = await asyncio.to_thread(chat, messages, tools, choice)
                except Exception as exc:
                    if not (last and _refused(exc)):
                        raise
                    message = {}
                content, thought = split_reasoning(message)
                if last and not content:
                    # Told to answer, the model called the tool again. Some APIs refuse
                    # that turn and others return the call with no text. Ask once more
                    # with the search results written out and no tool on offer.
                    turns += 1
                    message = await asyncio.to_thread(chat, _flatten(messages), [], "none")
                    content, thought = split_reasoning(message)
                if thought:
                    thoughts.append(thought)
                calls = message.get("tool_calls") or []
                if not calls or last:
                    text = content
                    break
                messages.append(_assistant_turn(message))
                for call in calls:
                    function = call.get("function") or {}
                    name = function.get("name", "")
                    try:
                        arguments = json.loads(function.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        arguments = None
                    if name not in names:
                        output = f"Tool error: there is no tool named {name!r}."
                    elif not isinstance(arguments, dict):
                        output = "Tool error: the arguments were not a JSON object."
                    else:
                        result = await asyncio.wait_for(session.call_tool(name, arguments), SERVER_TIMEOUT)
                        output = _result_text(result)
                        if not output.startswith("Tool error:"):
                            searches.append(str(arguments.get("query", "")))
                    messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": output})
    # Citation numbers mean something only if the model saw the numbered sources.
    answer = parse_answer(text, docs if searches else (), "\n\n".join(thoughts))
    answer.used_tool = bool(searches)
    answer.meta.update({"searches": searches, "chat_turns": turns})
    if limit_hit:
        answer.meta["search_limit"] = True
    return answer


def _leaf(exc: BaseException) -> BaseException:
    """The first real error inside the exception groups that task groups raise."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def _run(make: Callable[[], Any]) -> Any:
    """Run a coroutine to completion, also when called from inside an event loop (a notebook)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(make())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(make())).result()


def mcp_channel(
    chat: ToolChatFn,
    instructions: str = TOOL_INSTRUCTIONS,
    max_searches: int = 3,
    require_search: bool = True,
    search_log: Optional[str] = None,
) -> AnswerFn:
    """Test a model by serving the sources through an MCP ``search`` tool.

    ``chat`` is a tool-calling chat function, for example from
    ``openai_tool_chat``. With ``require_search`` the first turn must call
    the tool, so every answer has seen the sources. Turn it off to also
    measure how often the model searches at all; an answer given without a
    search is reported with ``used_tool`` false and no citations.
    ``max_searches`` caps the rounds of tool calls. After that the model is
    told to answer, and ``meta["search_limit"]`` is set on the answer.
    ``search_log`` appends every search call to a JSON Lines file.

    The returned function is what ``run_tests`` expects. Each call starts its
    own server process, so runs never share state.
    """
    if max_searches < 1:
        raise ValueError("max_searches must be at least 1")
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def answer(question: str, docs: Sequence[Doc]) -> Answer:
        with tempfile.TemporaryDirectory(prefix="ragcause-") as folder:
            docs_path = os.path.join(folder, "docs.json")
            with open(docs_path, "w", encoding="utf-8") as handle:
                json.dump([asdict(doc) for doc in docs], handle, ensure_ascii=False)
            args = ["-m", "ragcause.mcp_server", "--docs", docs_path]
            if search_log:
                args += ["--log", os.path.abspath(search_log)]
            path = os.pathsep.join(p for p in (package_root, os.environ.get("PYTHONPATH", "")) if p)
            params = StdioServerParameters(command=sys.executable, args=args, env={"PYTHONPATH": path})
            log_path = os.path.join(folder, "server.log")
            with open(log_path, "w+", encoding="utf-8") as errlog:
                try:
                    return _run(
                        lambda: _converse(
                            chat, question, docs, params, errlog, instructions, max_searches, require_search
                        )
                    )
                except BaseException as exc:
                    leaf = _leaf(exc)
                    errlog.flush()
                    errlog.seek(0)
                    tail = errlog.read()[-800:].strip()
                    if tail:
                        leaf.add_note(f"MCP server output:\n{tail}")
                    if leaf is exc:
                        raise
                    raise leaf from None

    return answer
