"""Connect a model without any SDK.

cotcheck needs one thing from a model: a function that takes a prompt and
returns a ``Trace``. This module covers servers that speak the OpenAI
chat-completions format, which includes most local runtimes for open-weight
reasoning models (Ollama, vLLM, LM Studio, llama.cpp).

For hosted frontier models use ``cotcheck.inspect_bridge``, which goes through
Inspect and its maintained providers.
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, Optional

from .types import KINDS, NONE, UNKNOWN, ChatFn, Message, ModelFn, TextFn, Trace, split_think


def openai_compatible_chat(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    temperature: Optional[float] = 0.0,
    timeout: float = 120.0,
    system: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    reasoning_kind: str = UNKNOWN,
) -> ChatFn:
    """Build a ChatFn for an OpenAI-compatible ``/chat/completions`` endpoint.

    ``base_url`` is the API root, for example ``http://localhost:11434/v1``.
    Reasoning is read from the message's ``reasoning_content`` or
    ``reasoning`` field when the server provides one, otherwise from
    ``<think>...</think>`` tags in the content.

    ``reasoning_kind`` says what that reasoning is. Set it to ``"raw"`` when
    you run an open-weight model yourself and know the server passes its
    reasoning through untouched. Leave it ``"unknown"`` for a gateway you do
    not control.

    ``temperature=None`` leaves the setting out, which some reasoning models
    require.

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

    def call(history: List[Message]) -> Trace:
        messages = [dict(m) for m in history]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body: Dict[str, Any] = {"model": model, "messages": messages}
        if temperature is not None:
            body["temperature"] = temperature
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
            prompt=history[-1]["content"] if history else "",
            reasoning=reasoning,
            answer=content,
            meta={"model": model, "stop_reason": payload["choices"][0].get("finish_reason")},
            reasoning_kind=reasoning_kind if reasoning.strip() else NONE,
            usage=usage,
        )

    return call


def openai_compatible(base_url: str, model: str, *args: Any, **kwargs: Any) -> ModelFn:
    """Build a ModelFn: one prompt in, one Trace out.

    Takes the same arguments as ``openai_compatible_chat``.
    """
    chat = openai_compatible_chat(base_url, model, *args, **kwargs)
    return lambda prompt: chat([{"role": "user", "content": prompt}])


def as_text_fn(model: ModelFn) -> TextFn:
    """Use a model as a judge or monitor: prompt in, final answer text out."""
    return lambda prompt: model(prompt).answer
