"""Spending and rate limits, and telling a permanent error from a passing one.

A frontier run fails in dull ways: a wrong key, a used-up quota, a free tier
that allows a few thousand tokens a minute. This module handles those once so
the evals do not have to.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Callable, Deque, Iterator, List, Optional, Tuple


class BudgetExceeded(RuntimeError):
    """The run reached its call limit. Finished calls are still in the cache."""


class Budget:
    """A cap on new model calls. Share one between the model, judge and reader."""

    def __init__(self, max_calls: Optional[int] = None) -> None:
        if max_calls is not None and max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        self.max_calls = max_calls
        self.spent = 0
        self._lock = threading.Lock()

    def spend(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.spent >= self.max_calls:
                raise BudgetExceeded(f"reached the limit of {self.max_calls} new calls")
            self.spent += 1


class RateLimiter:
    """Hold calls back to stay under requests and tokens per minute.

    Tokens are only known after a reply, so a call waits until the tokens used
    in the last minute are below the limit. One large reply can still overshoot.
    """

    def __init__(
        self,
        rpm: Optional[int] = None,
        tpm: Optional[int] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        for name, value in (("rpm", rpm), ("tpm", tpm)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")
        self.rpm, self.tpm = rpm, tpm
        self._clock, self._sleep = clock, sleep
        self._calls: Deque[float] = deque()
        self._tokens: Deque[Tuple[float, float]] = deque()
        self._lock = threading.Lock()
        self.waited = 0.0

    def _delay(self, now: float) -> float:
        while self._calls and now - self._calls[0] >= 60:
            self._calls.popleft()
        while self._tokens and now - self._tokens[0][0] >= 60:
            self._tokens.popleft()
        delay = 0.0
        if self.rpm and len(self._calls) >= self.rpm:
            delay = 60 - (now - self._calls[0])
        if self.tpm and sum(n for _, n in self._tokens) >= self.tpm:
            delay = max(delay, 60 - (now - self._tokens[0][0]))
        return delay

    def wait(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                delay = self._delay(now)
                if delay <= 0:
                    self._calls.append(now)
                    return
                self.waited += delay
            self._sleep(delay)

    def record(self, tokens: float) -> None:
        with self._lock:
            self._tokens.append((self._clock(), tokens))


# Order matters: the first match names the problem.
_PERMANENT: Tuple[Tuple[str, str], ...] = (
    (r"api[_ ]key[_ ]invalid|invalid[_ ]api[_ ]key|api key not valid|incorrect api key|authentication_?error|\b401\b",
     "The provider rejected the API key. Check its value, and that it belongs to this provider."),
    (r"insufficient_quota|credit balance is too low|billing_hard_limit",
     "The account has no quota or credit left."),
    (r"model_not_found|model not found|\bnot_found_error\b|does not exist|\b404\b",
     "The provider does not know this model name, or the key has no access to it."),
    (r"permission_?denied|permission_error|\b403\b",
     "The provider refused access. The key may lack permission, or the network may block the host."),
)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: List[int] = []
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.append(id(current))
        yield current
        current = current.__cause__ or current.__context__


def permanent_reason(exc: BaseException) -> Optional[str]:
    """One plain sentence if retrying cannot help, else None."""
    chain = list(_chain(exc))
    if any(isinstance(e, BudgetExceeded) for e in chain):
        return str(next(e for e in chain if isinstance(e, BudgetExceeded)))
    # The provider's own message is the last line or so of a wrapped error, and
    # anything earlier may quote the prompt. Only the tail is searched.
    text = "\n".join(f"{type(e).__name__}: {str(e)[-1500:]}" for e in chain)
    if re.search(r"rate.?limit|\b429\b|overloaded", text, re.IGNORECASE) and "insufficient_quota" not in text:
        return None
    for pattern, reason in _PERMANENT:
        if re.search(pattern, text, re.IGNORECASE):
            return reason
    return None


def short_error(exc: BaseException, limit: int = 200) -> str:
    """The useful end of an error message on one line."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    text = lines[-1] if lines else ""
    return f"{type(exc).__name__}: {text}"[:limit]
