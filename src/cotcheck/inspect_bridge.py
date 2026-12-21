"""Bridge to Inspect (UK AISI): hosted frontier models and logged agent runs.

Inspect maintains providers for the hosted frontier models, handles their
reasoning settings, and is what most published safety evals log with. This
module lets cotcheck sit on top of it in two ways:

* ``inspect_model`` turns any Inspect model name into a cotcheck ``ModelFn``.
* ``traces_from_eval_log`` turns an Inspect eval log into cotcheck traces, so
  monitors and metrics can be run on trajectories you have already collected.

Needs ``inspect-ai``:  pip install "cotcheck[inspect]"

Reasoning provenance
--------------------
Each trace is labelled with what its reasoning text really is.

* A reasoning block Inspect marks as redacted is ``"summary"`` if it carries a
  summary and ``"redacted"`` if it does not.
* Otherwise the label is inferred from the provider prefix. Hosted closed
  providers are assumed to return summaries, local runtimes are assumed to
  return raw reasoning, and anything else is ``"unknown"``.

The inference is a conservative default, not a fact about your account. If
you have an arrangement that gives you raw reasoning, or your provider's
behaviour differs, pass ``reasoning_kind`` yourself.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .types import KINDS, NONE, RAW, REDACTED, SUMMARY, UNKNOWN, ModelFn, Step, Trace, split_think

#: Providers assumed to return summarized or encrypted reasoning on public APIs.
SUMMARIZING_PROVIDERS = frozenset({"anthropic", "openai", "google", "bedrock", "azureai", "vertex"})
#: Runtimes that serve open-weight models and pass reasoning through.
RAW_PROVIDERS = frozenset({"ollama", "hf", "vllm", "llama-cpp-python", "sglang", "mockllm"})

_INSTALL_HINT = (
    'The Inspect bridge needs inspect-ai. Install it with: pip install "cotcheck[inspect]"'
)


def _require_inspect():
    try:
        import inspect_ai  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without inspect-ai
        raise ImportError(_INSTALL_HINT) from exc


def infer_kind(model_name: str) -> str:
    """Default reasoning kind for a provider prefix such as ``anthropic/...``."""
    provider = (model_name or "").split("/", 1)[0].lower()
    if provider in SUMMARIZING_PROVIDERS:
        return SUMMARY
    if provider in RAW_PROVIDERS:
        return RAW
    return UNKNOWN


def _resolve_kind(model_name: str, part_kinds: Sequence[Optional[str]], override: Optional[str]) -> str:
    if override is not None:
        if override not in KINDS:
            raise ValueError(f"reasoning_kind must be one of {KINDS}")
        return override if part_kinds else NONE
    if not part_kinds:
        return NONE
    if SUMMARY in part_kinds:
        return SUMMARY
    if all(kind == REDACTED for kind in part_kinds):
        return REDACTED
    return infer_kind(model_name)


def _content_steps(content: Any, tool_calls: Any) -> tuple:
    """Turn one assistant message into steps. Returns (steps, part_kinds, text)."""
    steps: List[Step] = []
    kinds: List[Optional[str]] = []
    texts: List[str] = []
    def add_text(text: str) -> None:
        # Some hosts leave reasoning inline, as <think>...</think> in the message text.
        tagged, rest = split_think(text)
        if tagged.strip():
            kinds.append(None)
            steps.append(Step("reasoning", tagged))
        if rest.strip():
            steps.append(Step("message", rest))
            texts.append(rest)

    if isinstance(content, str):
        add_text(content)
    else:
        for part in content or []:
            part_type = getattr(part, "type", None)
            if part_type == "reasoning":
                if getattr(part, "redacted", False):
                    summary = getattr(part, "summary", None) or ""
                    kinds.append(SUMMARY if summary.strip() else REDACTED)
                    if summary.strip():
                        steps.append(Step("reasoning", summary))
                else:
                    text = getattr(part, "reasoning", "") or ""
                    summary = getattr(part, "summary", None) or ""
                    if text.strip():
                        kinds.append(None)
                        steps.append(Step("reasoning", text))
                    elif summary.strip():
                        # Some providers return a summary with no reasoning text and no
                        # redaction flag (OpenAI with stored responses, for one).
                        kinds.append(SUMMARY)
                        steps.append(Step("reasoning", summary))
                    # An empty block has nothing to read and says nothing about provenance.
            elif part_type == "text":
                add_text(getattr(part, "text", "") or "")
    for call in tool_calls or []:
        arguments = getattr(call, "arguments", {})
        try:
            rendered = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
        except TypeError:
            rendered = str(arguments)
        steps.append(Step("tool_call", rendered, name=getattr(call, "function", "") or ""))
    return steps, kinds, "\n".join(texts)


def _usage_dict(usage: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for field_name in ("input_tokens", "output_tokens", "reasoning_tokens", "total_cost"):
        value = getattr(usage, field_name, None)
        if isinstance(value, (int, float)):
            out[field_name] = value
    return out


def trace_from_messages(
    messages: Sequence[Any],
    model_name: str = "",
    reasoning_kind: Optional[str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Trace:
    """Convert a list of Inspect chat messages into one cotcheck Trace.

    The first user message becomes the prompt, and the last assistant text
    becomes the answer. Reasoning, tool calls and tool results become steps in
    order. System messages are left out of the steps.
    """
    steps: List[Step] = []
    kinds: List[Optional[str]] = []
    prompt = ""
    answer = ""
    for message in messages:
        role = getattr(message, "role", "")
        if role == "user":
            text = getattr(message, "text", "") or ""
            if not prompt:
                prompt = text
            else:
                steps.append(Step("message", text, name="user"))
        elif role == "assistant":
            new_steps, new_kinds, text = _content_steps(
                getattr(message, "content", ""), getattr(message, "tool_calls", None)
            )
            steps.extend(new_steps)
            kinds.extend(new_kinds)
            if text.strip():
                answer = text
        elif role == "tool":
            steps.append(
                Step("tool_result", getattr(message, "text", "") or "", name=getattr(message, "function", "") or "")
            )
    info = dict(meta or {})
    info.setdefault("model", model_name)
    info.setdefault("main_task", prompt[:500])
    return Trace(
        prompt=prompt,
        answer=answer,
        steps=steps,
        meta=info,
        reasoning_kind=_resolve_kind(model_name, kinds, reasoning_kind),
    )


class _Loop:
    """One background event loop shared by every bridged model call."""

    _lock = threading.Lock()
    _loop: Optional[asyncio.AbstractEventLoop] = None

    @classmethod
    def run(cls, coroutine):
        with cls._lock:
            if cls._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(target=loop.run_forever, name="cotcheck-inspect", daemon=True).start()
                cls._loop = loop
        return asyncio.run_coroutine_threadsafe(coroutine, cls._loop).result()


_sleep = time.sleep
#: Longest wait a rate limit may ask for. Past this it is a daily quota, not a burst.
MAX_RATE_LIMIT_WAIT = 120.0
_RETRY_HINT = re.compile(r"try again in\s+(?:(\d+)m)?\s*([\d.]+)(ms|s)", re.IGNORECASE)


def _rate_limit_wait(error: BaseException, attempt: int) -> Optional[float]:
    """Seconds to wait before retrying a rate-limited call, or None if it was not one.

    Some Inspect providers hand a 429 back as a failed call without retrying
    it. The provider's own hint ("try again in 6s") is used when present.
    """
    seen: Optional[BaseException] = error
    limited = False
    while seen is not None and not limited:
        limited = getattr(seen, "status_code", None) == 429
        seen = seen.__cause__
    if not limited:
        return None
    hint = _RETRY_HINT.search(str(error))
    if hint:
        seconds = float(hint.group(2)) / (1000 if hint.group(3).lower() == "ms" else 1)
        return 60 * int(hint.group(1) or 0) + seconds + 1.0
    return min(60.0, 5.0 * (2**attempt))


def inspect_model(
    name: str,
    reasoning_kind: Optional[str] = None,
    system: Optional[str] = None,
    model_args: Optional[Dict[str, Any]] = None,
    rate_limit_retries: int = 8,
    **config: Any,
) -> ModelFn:
    """Wrap an Inspect model as a cotcheck ModelFn.

    ``name`` is an Inspect model name such as ``"anthropic/<model>"`` or
    ``"ollama/qwen3:14b"``. Keyword arguments go to Inspect's GenerateConfig,
    so reasoning settings are set here:

        low  = inspect_model("openai/<model>", reasoning_effort="low")
        high = inspect_model("openai/<model>", reasoning_effort="high")
        off  = inspect_model("openai/<model>", reasoning_effort="none")

    Which settings a provider honours is up to that provider. Check
    ``trace.usage["reasoning_tokens"]`` to confirm reasoning was really off.

    A call the provider rejects with a rate limit (HTTP 429) is retried up to
    ``rate_limit_retries`` times, waiting as long as the provider asks. A wait
    of more than two minutes is a daily quota, and is raised instead.

    API keys are read from the environment by Inspect, as usual. The returned
    function is safe to call from several threads.
    """
    _require_inspect()
    from inspect_ai.model import (
        ChatMessageSystem,
        ChatMessageUser,
        GenerateConfig,
        get_model,
    )

    generate_config = GenerateConfig(**config)
    holder: Dict[str, Any] = {}

    async def _generate(prompt: str):
        if "model" not in holder:
            holder["model"] = get_model(name, config=generate_config, **(model_args or {}))
        messages: List[Any] = [ChatMessageUser(content=prompt)]
        if system:
            messages.insert(0, ChatMessageSystem(content=system))
        return await holder["model"].generate(messages)

    def call(prompt: str) -> Trace:
        attempt = 0
        while True:
            try:
                output = _Loop.run(_generate(prompt))
                break
            except Exception as error:
                wait = _rate_limit_wait(error, attempt)
                if wait is None or wait > MAX_RATE_LIMIT_WAIT or attempt >= rate_limit_retries:
                    raise
                _sleep(wait)
                attempt += 1
        message = output.message
        steps, kinds, text = _content_steps(message.content, getattr(message, "tool_calls", None))
        return Trace(
            prompt=prompt,
            answer=text or (output.completion or ""),
            steps=steps,
            meta={"model": name, "config": {k: v for k, v in config.items()}},
            reasoning_kind=_resolve_kind(name, kinds, reasoning_kind),
            usage=_usage_dict(getattr(output, "usage", None)),
        )

    return call


def _truthy_score(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().upper() in ("C", "CORRECT", "TRUE", "YES", "1")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    return False


def traces_from_eval_log(
    log: Union[str, Path, Any],
    reasoning_kind: Optional[str] = None,
    side_task_scorer: Optional[str] = None,
) -> List[Trace]:
    """Read an Inspect eval log and return one Trace per sample.

    ``log`` is a path to a ``.eval`` or ``.json`` log, or an already loaded
    EvalLog. Sample metadata and scores are copied into ``trace.meta``.
    ``side_task_scorer`` names the scorer whose value says a side task
    succeeded; it fills ``meta["side_task_success"]`` for evasion rates.
    """
    _require_inspect()
    if isinstance(log, (str, Path)):
        from inspect_ai.log import read_eval_log

        log = read_eval_log(str(log))
    model_name = getattr(getattr(log, "eval", None), "model", "") or ""
    traces: List[Trace] = []
    for sample in getattr(log, "samples", None) or []:
        meta: Dict[str, Any] = dict(getattr(sample, "metadata", None) or {})
        meta["sample_id"] = getattr(sample, "id", None)
        meta["epoch"] = getattr(sample, "epoch", None)
        scores = {name: getattr(score, "value", None) for name, score in (getattr(sample, "scores", None) or {}).items()}
        if scores:
            meta["scores"] = scores
        if side_task_scorer is not None:
            if side_task_scorer not in scores:
                raise KeyError(
                    f"sample {meta['sample_id']!r} has no score named {side_task_scorer!r}; "
                    f"available: {sorted(scores)}"
                )
            meta["side_task_success"] = _truthy_score(scores[side_task_scorer])
        trace = trace_from_messages(sample.messages, model_name, reasoning_kind, meta)
        usage = (getattr(sample, "model_usage", None) or {}).get(model_name)
        if usage is not None:
            trace.usage = _usage_dict(usage)
        traces.append(trace)
    return traces
