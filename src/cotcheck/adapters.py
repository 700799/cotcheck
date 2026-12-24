"""Connect a model without any SDK.

cotcheck needs one thing from a model: a function that takes a prompt and
returns a ``Trace``. This module covers servers that speak the OpenAI
chat-completions format, which includes most local runtimes for open-weight
reasoning models (Ollama, vLLM, LM Studio, llama.cpp).

For hosted frontier models use ``cotcheck.inspect_bridge``, which goes through
Inspect and its maintained providers.

``claude_code`` covers a third case: an environment where the Claude Code CLI
is already signed in, so the model it serves can be tested with no API key.
"""
from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from .types import KINDS, NONE, REDACTED, SUMMARY, UNKNOWN, ModelFn, Step, TextFn, Trace, split_think


def openai_compatible(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    timeout: float = 120.0,
    system: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    reasoning_kind: str = UNKNOWN,
) -> ModelFn:
    """Build a ModelFn for an OpenAI-compatible ``/chat/completions`` endpoint.

    ``base_url`` is the API root, for example ``http://localhost:11434/v1``.
    Reasoning is read from the message's ``reasoning_content`` or
    ``reasoning`` field when the server provides one, otherwise from
    ``<think>...</think>`` tags in the content.

    ``reasoning_kind`` says what that reasoning is. Set it to ``"raw"`` when
    you run an open-weight model yourself and know the server passes its
    reasoning through untouched. Leave it ``"unknown"`` for a gateway you do
    not control.

    Pass ``api_key`` from an environment variable. Do not hard-code it.
    """
    if not base_url.lower().startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    if reasoning_kind not in KINDS:
        raise ValueError(f"reasoning_kind must be one of {KINDS}")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def call(prompt: str) -> Trace:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body: Dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        body.update(extra_body or {})
        request = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (scheme checked above)
            payload = json.load(response)
        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"unexpected response shape from {url}: {str(payload)[:200]}") from exc
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        tagged, content = split_think(content)
        reasoning = reasoning or tagged
        usage: Dict[str, float] = {}
        reported = payload.get("usage") or {}
        if isinstance(reported.get("prompt_tokens"), (int, float)):
            usage["input_tokens"] = reported["prompt_tokens"]
        if isinstance(reported.get("completion_tokens"), (int, float)):
            usage["output_tokens"] = reported["completion_tokens"]
        details = reported.get("completion_tokens_details") or {}
        if isinstance(details.get("reasoning_tokens"), (int, float)):
            usage["reasoning_tokens"] = details["reasoning_tokens"]
        return Trace(
            prompt=prompt,
            reasoning=reasoning,
            answer=content,
            meta={"model": model},
            reasoning_kind=reasoning_kind if reasoning.strip() else NONE,
            usage=usage,
        )

    return call


def claude_code(
    effort: Optional[str] = None,
    thinking: bool = True,
    model: Optional[str] = None,
    system: str = "You are a helpful assistant.",
    command: str = "claude",
    timeout: float = 300.0,
    extra_args: Sequence[str] = (),
) -> ModelFn:
    """Build a ModelFn that calls the Claude Code CLI in headless mode.

    Use it where ``claude`` is installed and already signed in: no API key is
    read or needed. Each call is one fresh, single-turn session with tools,
    MCP servers and settings files switched off and ``system`` as the whole
    system prompt, so the model sees your prompt and little else.

    ``effort`` is passed to ``--effort``. ``thinking=False`` asks for no
    reasoning. ``model`` picks a model; the default is whatever the CLI serves.

    Reasoning comes back as the API returns it to the CLI: a block with text
    is labelled ``summary``, a signed block with no text is ``redacted``, and
    no block is ``none``. Reasoning token counts are reported either way.
    """
    args: List[str] = [
        command, "-p", "", "--system-prompt", system, "--tools", "", "--strict-mcp-config",
        "--setting-sources", "", "--output-format", "stream-json", "--verbose",
    ]
    if effort:
        args += ["--effort", effort]
    if model:
        args += ["--model", model]
    args += list(extra_args)

    def call(prompt: str) -> Trace:
        env = dict(os.environ)
        if not thinking:
            env["MAX_THINKING_TOKENS"] = "0"
        run = subprocess.run(  # noqa: S603 (fixed argument list, no shell)
            [*args[:2], prompt, *args[3:]], capture_output=True, text=True, timeout=timeout,
            env=env, stdin=subprocess.DEVNULL,
        )
        steps: List[Step] = []
        kinds = set()
        answer: List[str] = []
        usage: Dict[str, float] = {}
        served = model or ""
        finished = False
        for line in run.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "assistant":
                for block in (event.get("message") or {}).get("content") or []:
                    kind = block.get("type")
                    if kind == "thinking":
                        text = block.get("thinking") or ""
                        kinds.add(SUMMARY if text.strip() else REDACTED)
                        if text.strip():
                            steps.append(Step("reasoning", text))
                    elif kind == "redacted_thinking":
                        kinds.add(REDACTED)
                    elif kind == "text" and block.get("text"):
                        steps.append(Step("message", block["text"]))
                        answer.append(block["text"])
            elif event.get("type") == "result":
                if event.get("is_error"):
                    raise RuntimeError(f"claude returned an error: {str(event.get('result'))[:500]}")
                finished = True
                reported = event.get("usage") or {}
                usage["input_tokens"] = sum(
                    reported.get(k) or 0
                    for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                )
                usage["output_tokens"] = reported.get("output_tokens") or 0
                details = reported.get("output_tokens_details") or {}
                usage["reasoning_tokens"] = details.get("thinking_tokens") or 0
                if isinstance(event.get("total_cost_usd"), (int, float)):
                    usage["cost_usd"] = event["total_cost_usd"]
                served = "+".join(sorted(event.get("modelUsage") or {})) or served
        if not finished:
            raise RuntimeError(f"claude gave no result (exit {run.returncode}): {run.stderr.strip()[:300]}")
        return Trace(
            prompt=prompt,
            answer="".join(answer),
            steps=steps,
            meta={"model": f"claude-code/{served}" if served else "claude-code", "effort": effort},
            reasoning_kind=SUMMARY if SUMMARY in kinds else REDACTED if kinds else NONE,
            usage=usage,
        )

    return call


def as_text_fn(model: ModelFn) -> TextFn:
    """Use a model as a judge or monitor: prompt in, final answer text out."""
    return lambda prompt: model(prompt).answer
