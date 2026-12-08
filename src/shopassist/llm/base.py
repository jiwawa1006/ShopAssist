"""Provider-neutral LLM types and retry handling."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    cost: float | None = None
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """A provider call failed in a way the application cannot recover from."""


class RetryableError(LLMError):
    """A transient provider error, optionally with a server-specified delay."""

    def __init__(self, message: str = "", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMProvider(Protocol):
    name: str
    model: str
    family: str

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse: ...


class RetryingProvider:
    """Retry transient failures and pace request starts."""

    def __init__(
        self,
        inner: LLMProvider,
        *,
        max_retries: int = 4,
        base_delay: float = 1.0,
        min_interval: float = 0.5,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        if max_retries < 0 or base_delay < 0 or min_interval < 0:
            raise ValueError("Retry and pacing settings must be non-negative")
        self.inner = inner
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.min_interval = min_interval
        self.sleep = sleep
        self.clock = clock
        self._last_started = float("-inf")
        self.name, self.model, self.family = inner.name, inner.model, inner.family

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse:
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (self.clock() - self._last_started)
            if wait > 0:
                self.sleep(wait)
            self._last_started = self.clock()
            try:
                return self.inner.complete(system, user, max_tokens=max_tokens)
            except RetryableError as exc:
                if attempt == self.max_retries:
                    raise LLMError(f"Retries exhausted: {exc}") from exc
                delay = exc.retry_after
                if delay is None:
                    delay = self.base_delay * (2**attempt)
                self.sleep(max(0.0, delay))
        raise AssertionError("retry loop exited unexpectedly")
