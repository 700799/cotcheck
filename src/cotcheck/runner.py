"""Runner: retries, an on-disk cache and usage totals around any model.

Frontier-model evals are slow and cost money. Wrapping the model in a Runner
means a crashed or repeated run replays finished calls from disk instead of
paying for them again, and you can see what the run cost in tokens.

    model = Runner(my_model, name="provider/model@high", cache_path="runs/model.jsonl")

The cache stores prompts and full traces in plain text. Keep it out of version
control if your prompts or traces are sensitive.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from typing import Callable, Dict, Optional

from .limits import Budget, RateLimiter, permanent_reason
from .types import ModelFn, Trace


class Runner:
    """Wrap a ModelFn. The wrapped object is itself a ModelFn and is thread-safe.

    ``name`` should identify the model and its settings (effort level, system
    prompt version). It is part of the cache key, so two configurations never
    share cached answers.

    Repeated calls with the same prompt are cached separately, in call order,
    so sampling several trials per item still works. Call ``reset()`` before a
    second pass over the same prompts to replay the first pass from cache.

    Errors a retry cannot fix (a rejected key, an unknown model, no credit) are
    raised at once. ``budget`` caps new calls and ``limiter`` paces them; share
    one of each between Runners that draw on the same account.
    """

    def __init__(
        self,
        model: ModelFn,
        name: str = "",
        cache_path: Optional[str] = None,
        retries: int = 2,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        budget: Optional[Budget] = None,
        limiter: Optional[RateLimiter] = None,
    ) -> None:
        if retries < 0:
            raise ValueError("retries must be >= 0")
        self.model = model
        self.name = name
        self.cache_path = cache_path
        self.retries = retries
        self.backoff = backoff
        self._sleep = sleep
        self.budget = budget
        self.limiter = limiter
        self._mend = False      # the cache file ends mid-line, after a crash
        self._lock = threading.Lock()
        self._seen: Dict[str, int] = defaultdict(int)
        self._cache: Dict[str, dict] = {}
        self.calls = 0
        self.cache_hits = 0
        self.retried = 0
        self.usage: Dict[str, float] = defaultdict(float)
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as handle:
                for line in handle:
                    self._mend = not line.endswith("\n")
                    try:
                        row = json.loads(line)
                        self._cache[row["key"]] = row["trace"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        continue    # a blank line, or a row cut short by a crash: that call is redone

    def reset(self) -> None:
        """Forget which prompts were seen this pass, so the next pass replays from cache."""
        with self._lock:
            self._seen.clear()

    def _key(self, prompt: str, occurrence: int) -> str:
        raw = f"{self.name}\x00{occurrence}\x00{prompt}".encode()
        return hashlib.sha256(raw).hexdigest()

    def __call__(self, prompt: str) -> Trace:
        with self._lock:
            self._seen[prompt] += 1
            key = self._key(prompt, self._seen[prompt])
            cached = self._cache.get(key)
            self.calls += 1
            if cached is not None:
                self.cache_hits += 1
        if cached is not None:
            return Trace.from_dict(cached)

        attempt = 0
        while True:
            try:
                if self.budget:
                    self.budget.spend()
                if self.limiter:
                    self.limiter.wait()
                trace = self.model(prompt)
                break
            except Exception as exc:
                if attempt >= self.retries or permanent_reason(exc):
                    raise
                with self._lock:
                    self.retried += 1
                self._sleep(self.backoff * (2 ** attempt))
                attempt += 1

        if self.limiter:
            used = trace.usage
            self.limiter.record(used.get("input_tokens", 0) + used.get("output_tokens", 0))
        row = trace.to_dict()
        with self._lock:
            self._cache[key] = row
            for field_name, value in trace.usage.items():
                if isinstance(value, (int, float)):
                    self.usage[field_name] += value
            if self.cache_path:
                folder = os.path.dirname(self.cache_path)
                if folder:
                    os.makedirs(folder, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as handle:
                    if self._mend:
                        handle.write("\n")
                        self._mend = False
                    handle.write(json.dumps({"key": key, "trace": row}, ensure_ascii=False) + "\n")
        return trace

    def summary(self) -> Dict[str, object]:
        """Calls made, cache hits, retries and token totals for new calls."""
        return {
            "name": self.name,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "new_calls": self.calls - self.cache_hits,
            "retried": self.retried,
            "usage": dict(self.usage),
        }
