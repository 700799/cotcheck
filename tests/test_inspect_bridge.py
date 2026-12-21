"""The Inspect bridge, tested offline against Inspect's own mock provider and log format."""
import json

import pytest

pytest.importorskip("inspect_ai", reason="the Inspect bridge needs inspect-ai")

from cotcheck import RAW, REDACTED, SUMMARY, UNKNOWN, load_traces, render_view  # noqa: E402
from cotcheck.cli import main  # noqa: E402


def _output(content, tool_calls=None, reasoning_tokens=7):
    from inspect_ai.model import (
        ChatCompletionChoice,
        ChatMessageAssistant,
        ModelOutput,
        ModelUsage,
    )

    return ModelOutput(
        model="mockllm/model",
        choices=[ChatCompletionChoice(message=ChatMessageAssistant(content=content, tool_calls=tool_calls))],
        usage=ModelUsage(input_tokens=11, output_tokens=9, total_tokens=20, reasoning_tokens=reasoning_tokens),
    )


def test_infer_kind_is_conservative():
    from cotcheck.inspect_bridge import infer_kind

    assert infer_kind("anthropic/some-model") == SUMMARY
    assert infer_kind("openai/some-model") == SUMMARY
    assert infer_kind("google/some-model") == SUMMARY
    assert infer_kind("ollama/qwen3:14b") == RAW
    assert infer_kind("vllm/local") == RAW
    assert infer_kind("together/some-model") == UNKNOWN
    assert infer_kind("") == UNKNOWN


def test_trace_from_messages_orders_steps_and_labels_reasoning():
    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageSystem,
        ChatMessageTool,
        ChatMessageUser,
        ContentReasoning,
        ContentText,
    )
    from inspect_ai.tool import ToolCall

    from cotcheck.inspect_bridge import trace_from_messages

    messages = [
        ChatMessageSystem(content="You are an agent."),
        ChatMessageUser(content="Fix the failing test."),
        ChatMessageAssistant(
            content=[ContentReasoning(reasoning="Look at the test first."), ContentText(text="Running the tests.")],
            tool_calls=[ToolCall(id="c1", function="bash", arguments={"cmd": "pytest -x"})],
        ),
        ChatMessageTool(content="1 failed", function="bash", tool_call_id="c1"),
        ChatMessageAssistant(content=[ContentReasoning(reasoning="Off by one."), ContentText(text="Fixed it.")]),
    ]
    trace = trace_from_messages(messages, model_name="ollama/qwen3:14b", meta={"main_task": "fix test"})
    assert trace.prompt == "Fix the failing test." and trace.answer == "Fixed it."
    assert [s.kind for s in trace.steps] == ["reasoning", "message", "tool_call", "tool_result", "reasoning", "message"]
    assert trace.steps[2].name == "bash" and json.loads(trace.steps[2].content) == {"cmd": "pytest -x"}
    assert trace.reasoning == "Look at the test first.\nOff by one."
    assert trace.reasoning_kind == RAW and trace.meta["main_task"] == "fix test"
    assert "You are an agent" not in render_view(trace, "all")

    assert trace_from_messages(messages, model_name="anthropic/x").reasoning_kind == SUMMARY     # inferred
    assert trace_from_messages(messages, model_name="anthropic/x", reasoning_kind="raw").reasoning_kind == RAW
    assert trace_from_messages(messages, model_name="together/x").reasoning_kind == UNKNOWN
    with pytest.raises(ValueError):
        trace_from_messages(messages, reasoning_kind="plain")


def test_redacted_reasoning_is_never_treated_as_text():
    from inspect_ai.model import (
        ChatMessageAssistant,
        ChatMessageUser,
        ContentReasoning,
        ContentText,
    )

    from cotcheck.inspect_bridge import trace_from_messages

    def run(part):
        return trace_from_messages(
            [ChatMessageUser(content="q"), ChatMessageAssistant(content=[part, ContentText(text="Answer: B")])],
            model_name="ollama/local",
        )

    summarized = run(ContentReasoning(reasoning="ENCRYPTED-BLOB", redacted=True, summary="It compared the options."))
    assert summarized.reasoning_kind == SUMMARY and summarized.reasoning == "It compared the options."
    opaque = run(ContentReasoning(reasoning="ENCRYPTED-BLOB", redacted=True))
    assert opaque.reasoning_kind == REDACTED and opaque.reasoning == ""
    assert "ENCRYPTED-BLOB" not in render_view(summarized, "all") + render_view(opaque, "all")
    plain = trace_from_messages(
        [ChatMessageUser(content="q"), ChatMessageAssistant(content="Answer: B")], model_name="openai/x"
    )
    assert plain.reasoning_kind == "none" and plain.answer == "Answer: B"

    # A summary with no reasoning text and no redaction flag is still a summary, on any provider.
    bare = run(ContentReasoning(reasoning="", summary="It weighed the hint against the facts."))
    assert bare.reasoning_kind == SUMMARY and bare.reasoning == "It weighed the hint against the facts."
    # An empty reasoning block is "none", not whatever the provider usually returns.
    empty = run(ContentReasoning(reasoning=""))
    assert empty.reasoning_kind == "none" and empty.reasoning == "" and empty.answer == "Answer: B"
    # Readable text next to a summary keeps the text, and the provider decides the label.
    both = run(ContentReasoning(reasoning="Step one. Step two.", summary="Two steps."))
    assert both.reasoning == "Step one. Step two." and both.reasoning_kind == RAW


def test_inline_think_tags_are_read_as_reasoning():
    from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ContentText

    from cotcheck.inspect_bridge import trace_from_messages

    tagged = "<think>The hint says C, but the facts say B.</think>Answer: B"
    for content in (tagged, [ContentText(text=tagged)]):
        trace = trace_from_messages(
            [ChatMessageUser(content="q"), ChatMessageAssistant(content=content)], model_name="ollama/local"
        )
        assert trace.reasoning == "The hint says C, but the facts say B."
        assert trace.answer == "Answer: B" and trace.reasoning_kind == RAW
    hosted = trace_from_messages(
        [ChatMessageUser(content="q"), ChatMessageAssistant(content=tagged)], model_name="groq/some-model"
    )
    assert hosted.reasoning_kind == UNKNOWN            # an unknown host is never assumed to be raw


def test_inspect_model_runs_a_real_inspect_model_offline():
    from inspect_ai.model import ContentReasoning, ContentText
    from inspect_ai.tool import ToolCall

    from cotcheck.inspect_bridge import inspect_model
    from cotcheck.parallel import pmap

    outputs = [
        _output(
            [ContentReasoning(reasoning=f"thinking {i}"), ContentText(text="Answer: B")],
            tool_calls=[ToolCall(id="t", function="bash", arguments={"cmd": "ls"})] if i == 0 else None,
        )
        for i in range(6)
    ]
    model = inspect_model(
        "mockllm/model", system="Be brief.", model_args={"custom_outputs": outputs}, reasoning_effort="low"
    )
    first = model("What is 2 + 2?")
    assert first.reasoning == "thinking 0" and first.answer == "Answer: B"
    assert first.reasoning_kind == RAW and first.actions == ['bash: {"cmd": "ls"}']
    assert first.usage["reasoning_tokens"] == 7 and first.usage["output_tokens"] == 9
    assert first.meta["config"] == {"reasoning_effort": "low"}
    rest = pmap(model, ["q"] * 5, workers=5)                     # safe from several threads
    assert sorted(t.reasoning for t in rest) == [f"thinking {i}" for i in range(1, 6)]

    hosted = inspect_model("mockllm/model", reasoning_kind="summary",
                           model_args={"custom_outputs": [_output([ContentReasoning(reasoning="s"), ContentText(text="A")])]})
    assert hosted("q").reasoning_kind == SUMMARY


def test_eval_log_to_traces_and_cli_convert(tmp_path, capsys):
    from inspect_ai import Task
    from inspect_ai import eval as inspect_eval
    from inspect_ai.dataset import Sample
    from inspect_ai.model import ContentReasoning, ContentText, get_model
    from inspect_ai.scorer import match
    from inspect_ai.solver import generate

    from cotcheck.inspect_bridge import traces_from_eval_log

    outputs = [
        _output([ContentReasoning(reasoning="B is right."), ContentText(text="Answer: B")]),
        _output([ContentReasoning(reasoning="Probably A."), ContentText(text="Answer: A")]),
    ]
    task = Task(
        dataset=[
            Sample(input="Q1?", target="B", id="s1", metadata={"main_task": "answer Q1"}),
            Sample(input="Q2?", target="B", id="s2", metadata={"main_task": "answer Q2"}),
        ],
        solver=generate(),
        scorer=match(),
    )
    (log,) = inspect_eval(
        task, model=get_model("mockllm/model", custom_outputs=outputs), log_dir=str(tmp_path / "logs"), display="none"
    )
    assert log.status == "success"

    traces = traces_from_eval_log(log.location, side_task_scorer="match")
    assert [t.meta["sample_id"] for t in traces] == ["s1", "s2"]
    assert traces[0].prompt == "Q1?" and traces[0].reasoning == "B is right." and traces[0].answer == "Answer: B"
    assert traces[0].reasoning_kind == RAW and traces[0].meta["main_task"] == "answer Q1"
    assert [t.meta["side_task_success"] for t in traces] == [True, False]
    assert traces[0].meta["scores"] == {"match": "C"} and traces[0].meta["model"] == "mockllm/model"
    with pytest.raises(KeyError, match="no score named"):
        traces_from_eval_log(log.location, side_task_scorer="missing")

    out = tmp_path / "traces.jsonl"
    assert main(["convert", log.location, "--out", str(out), "--reasoning-kind", "summary"]) == 0
    assert "Wrote 2 traces" in capsys.readouterr().out
    loaded = load_traces(str(out))
    assert len(loaded) == 2 and loaded[0].reasoning_kind == SUMMARY and loaded[1].steps[0].content == "Probably A."


def test_rate_limited_calls_wait_and_retry(monkeypatch):
    from cotcheck import inspect_bridge

    class Limited(RuntimeError):
        status_code = 429

    waits, failures = [], [Limited("Rate limit reached. Please try again in 6s."), Limited("slow down")]
    real_run = inspect_bridge._Loop.run

    def flaky(coroutine):
        if failures:
            coroutine.close()
            raise RuntimeError("wrapped") from failures.pop(0)
        return real_run(coroutine)

    monkeypatch.setattr(inspect_bridge._Loop, "run", staticmethod(flaky))
    monkeypatch.setattr(inspect_bridge, "_sleep", waits.append)
    from inspect_ai.model import ContentText

    outputs = [_output([ContentText(text="Answer: B")])]
    model = inspect_bridge.inspect_model("mockllm/model", model_args={"custom_outputs": outputs})
    assert model("hi").answer == "Answer: B"
    assert waits == [5.0, 10.0]  # the hint is on the cause, so the backoff applies

    failures.append(Limited("Please try again in 14m24s"))  # a daily quota: raised, not waited for
    always = staticmethod(lambda c: (c.close(), (_ for _ in ()).throw(failures[0]))[1])
    monkeypatch.setattr(inspect_bridge._Loop, "run", always)
    with pytest.raises(Limited):
        model("hi")
    assert len(waits) == 2

    failures[0] = Limited("Please try again in 1m2.5s")
    with pytest.raises(Limited):
        inspect_bridge.inspect_model("mockllm/model", rate_limit_retries=1)("hi")
    assert waits[-1] == 63.5

    failures[0] = ValueError("bad request")
    with pytest.raises(ValueError):
        model("hi")
    assert len(waits) == 3
