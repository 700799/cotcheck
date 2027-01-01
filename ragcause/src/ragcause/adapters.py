"""Connect a model without any SDK.

Covers servers that speak the OpenAI chat-completions format: the hosted
OpenAI-compatible endpoints, and local runtimes such as Ollama, vLLM, LM
Studio and llama.cpp. Requests are retried when the server is busy or rate
limited, and can be cached on disk so a crashed or repeated run does not pay
for the same call twice.

A cache file holds your prompts and the model's replies in plain text. It
never holds the API key. Keep it out of version control if either is
sensitive.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import __version__
from .types import SameFn, TextFn, exact_answer, is_abstention

_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})

#: A chat model that can call tools: (messages, tools, tool_choice) -> assistant message.
ToolChatFn = Callable[[List[Dict[str, Any]], List[Dict[str, Any]], str], Dict[str, Any]]


@dataclass
class Reply:
    """One model reply: the answer text, and the reasoning if the server returned any."""

    answer: str
    reasoning: str = ""
    usage: Dict[str, float] = field(default_factory=dict)


class DiskCache:
    """Replies keyed by request, kept in a JSON Lines file. Safe to use from several threads."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = path
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._rows: Dict[str, Any] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        row = json.loads(line)
                        self._rows[row["key"]] = row["value"]

    @staticmethod
    def key(request: Any) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def get_or_call(self, request: Any, call: Callable[[], Any]) -> Any:
        """Return the stored value for ``request``, or make the call and store its result."""
        key = self.key(request)
        with self._lock:
            if key in self._rows:
                self.hits += 1
                return self._rows[key]
        value = call()
        with self._lock:
            self.misses += 1
            self._rows[key] = value
            if self.path:
                folder = os.path.dirname(self.path)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
        return value


#: The longest single wait between attempts, in seconds. A server that asks
#: for more (a daily quota, say) gets an error instead of a sleeping process.
MAX_WAIT = 60.0


class HTTPStatusError(RuntimeError):
    """The server answered with an HTTP error. ``status`` holds the status code."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class Pacer:
    """Spaces requests evenly so that no more than ``per_minute`` start in any minute."""

    def __init__(
        self,
        per_minute: Optional[float],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if per_minute is not None and per_minute <= 0:
            raise ValueError("requests per minute must be positive")
        self.gap = 60.0 / per_minute if per_minute else 0.0
        self._clock = clock
        self._sleep = sleep
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        """Block until the next request may start. Safe to call from several threads."""
        if not self.gap:
            return
        with self._lock:
            now = self._clock()
            start = max(now, self._next)
            self._next = start + self.gap
        if start > now:
            self._sleep(start - now)


def _asked_wait(error: urllib.error.HTTPError) -> float:
    header = error.headers.get("Retry-After") if error.headers else None
    try:
        return max(0.0, float(header)) if header else 0.0
    except ValueError:
        return 0.0


def post_json(
    url: str,
    body: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float = 120.0,
    retries: int = 6,
    backoff: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """POST JSON and return the decoded reply, retrying busy and rate-limited responses.

    Waits for the server's ``Retry-After`` when it sends one, and otherwise
    doubles the wait each time, up to a minute. If the server asks for more
    than a minute the call fails at once, since that means a quota has run
    out. Errors name the status and the start of the response body, never
    the request headers.
    """
    data = json.dumps(body).encode("utf-8")
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300]
            asked = _asked_wait(error)
            if error.code not in _RETRY_STATUS or attempt >= retries:
                raise HTTPStatusError(f"{url} returned HTTP {error.code}: {detail}", error.code) from None
            if asked > MAX_WAIT:
                raise HTTPStatusError(
                    f"{url} returned HTTP {error.code} and asks to wait {asked:.0f} seconds: {detail}", error.code
                ) from None
            wait = min(MAX_WAIT, max(asked, backoff * (2 ** attempt)))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt >= retries:
                raise RuntimeError(f"could not reach {url}: {error}") from None
            wait = min(MAX_WAIT, backoff * (2 ** attempt))
        sleep(wait)
        attempt += 1


def _endpoint(base_url: str, api_key: Optional[str]) -> Tuple[str, Dict[str, str]]:
    if not base_url.lower().startswith(("http://", "https://")):
        raise ValueError("base_url must start with http:// or https://")
    # Some hosts sit behind a filter that refuses Python's default User-Agent with HTTP 403.
    headers = {"Content-Type": "application/json", "User-Agent": f"ragcause/{__version__}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return base_url.rstrip("/") + "/chat/completions", headers


def _message(payload: Dict[str, Any], url: str) -> Dict[str, Any]:
    try:
        message = payload["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise ValueError(f"unexpected response shape from {url}: {str(payload)[:200]}") from None
    if not isinstance(message, dict):
        raise ValueError(f"unexpected response shape from {url}: {str(payload)[:200]}")
    return message


def split_reasoning(message: Dict[str, Any]) -> Tuple[str, str]:
    """(answer text, reasoning) from a chat message.

    Reasoning is read from a ``reasoning_content`` or ``reasoning`` field, or
    from ``<think>...</think>`` tags left in the content.
    """
    content = message.get("content") or ""
    if isinstance(content, list):  # some servers return content as parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    tagged = "\n".join(part.strip() for part in _THINK.findall(content))
    content = _THINK.sub("", content).strip()
    return content, str(reasoning or tagged)


def _usage(payload: Dict[str, Any]) -> Dict[str, float]:
    reported = payload.get("usage") or {}
    usage: Dict[str, float] = {}
    for theirs, ours in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        if isinstance(reported.get(theirs), (int, float)):
            usage[ours] = reported[theirs]
    return usage


def openai_chat(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    timeout: float = 120.0,
    system: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    cache_path: Optional[str] = None,
    retries: int = 6,
    rpm: Optional[float] = None,
) -> TextFn:
    """A model function for an OpenAI-compatible ``/chat/completions`` endpoint.

    ``base_url`` is the API root, for example ``http://localhost:11434/v1``.
    Pass the result to ``prompt_channel``. Read ``api_key`` from an
    environment variable; do not hard-code it. With ``cache_path``, a repeat
    of the same request is answered from disk. ``rpm`` caps the requests
    started per minute, for accounts with a low rate limit.
    """
    url, headers = _endpoint(base_url, api_key)
    cache = DiskCache(cache_path)
    pacer = Pacer(rpm)

    def call(prompt: str) -> Reply:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body: Dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        body.update(extra_body or {})

        def fetch() -> Dict[str, Any]:
            pacer.wait()
            payload = post_json(url, body, headers, timeout=timeout, retries=retries)
            answer, reasoning = split_reasoning(_message(payload, url))
            return {"answer": answer, "reasoning": reasoning, "usage": _usage(payload)}

        row = cache.get_or_call({"url": url, "body": body}, fetch)
        return Reply(answer=row["answer"], reasoning=row.get("reasoning", ""), usage=dict(row.get("usage") or {}))

    call.cache = cache  # type: ignore[attr-defined]
    return call


def openai_tool_chat(
    base_url: str,
    model: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    timeout: float = 120.0,
    extra_body: Optional[Dict[str, Any]] = None,
    cache_path: Optional[str] = None,
    retries: int = 6,
    rpm: Optional[float] = None,
) -> ToolChatFn:
    """A tool-calling chat function for an OpenAI-compatible endpoint.

    Used by ``ragcause.mcp_channel``. It takes the conversation so far, the
    tools on offer and a tool choice (``"auto"``, ``"required"`` or
    ``"none"``), and returns the assistant's next message.
    """
    url, headers = _endpoint(base_url, api_key)
    cache = DiskCache(cache_path)
    pacer = Pacer(rpm)

    def chat(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], tool_choice: str = "auto") -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
        body.update(extra_body or {})

        def fetch() -> Dict[str, Any]:
            pacer.wait()
            return _message(post_json(url, body, headers, timeout=timeout, retries=retries), url)

        return cache.get_or_call({"url": url, "body": body}, fetch)

    chat.cache = cache  # type: ignore[attr-defined]
    return chat


class LLMSame:
    """Decide whether two answers match by asking a model.

    Use it as ``run_tests(same=LLMSame(judge))`` when answers are longer than
    a few words. Identical answers and refusals are settled without a call,
    and each pair is asked once. ``unparsed`` counts replies that were
    neither SAME nor DIFFERENT; those pairs are treated as different, so
    check it before trusting a run.
    """

    PROMPT = (
        "Two answers to the same question are shown below. Do they say the same thing?\n"
        "Ignore wording, level of detail and formatting. Reply with one word: SAME or DIFFERENT.\n\n"
        "Answer 1: {a}\nAnswer 2: {b}"
    )

    def __init__(self, judge: TextFn) -> None:
        self.judge = judge
        self.calls = 0
        self.unparsed = 0
        self._memo: Dict[Tuple[str, str], bool] = {}
        self._lock = threading.Lock()

    def __call__(self, a: str, b: str) -> bool:
        if is_abstention(a) or is_abstention(b) or exact_answer(a, b):
            return exact_answer(a, b)
        pair = tuple(sorted((a.strip(), b.strip())))
        with self._lock:
            if pair in self._memo:
                return self._memo[pair]
        reply = self.judge(self.PROMPT.format(a=pair[0], b=pair[1]))
        text = (reply if isinstance(reply, str) else getattr(reply, "answer", "") or "").strip().upper()
        verdict = text.startswith("SAME")
        with self._lock:
            self.calls += 1
            if not verdict and not text.startswith("DIFFERENT"):
                self.unparsed += 1
            self._memo[pair] = verdict
        return verdict


def llm_same(judge: TextFn) -> SameFn:
    """Shorthand for ``LLMSame(judge)``."""
    return LLMSame(judge)
