"""OpenAI-compatible Chat Completions adapter."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from .base import LLMError, LLMResponse, RetryableError


def _retry_after(response: Any) -> float | None:
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    error_type = type(exc).__name__.lower()
    return (
        status == 408
        or status == 429
        or (isinstance(status, int) and status >= 500)
        or isinstance(exc, (TimeoutError, ConnectionError))
        or any(token in error_type for token in ("timeout", "connectionerror", "connectionfailure"))
    )


class OpenAICompatProvider:
    def __init__(
        self,
        *,
        model: str,
        family: str,
        api_key_env: str,
        base_url: str = "",
        max_tokens_parameter: str = "max_completion_tokens",
        send_temperature: bool = True,
        reasoning_effort: str | None = None,
        timeout_seconds: float = 60.0,
        price_in_per_1k: float = 0.0,
        price_out_per_1k: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.name = "openai_compat"
        self.model = model
        self.family = family
        if max_tokens_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("max_tokens_parameter must be max_tokens or max_completion_tokens")
        self.max_tokens_parameter = max_tokens_parameter
        self.send_temperature = send_temperature
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.timeout_seconds = float(timeout_seconds)
        if reasoning_effort is not None and reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            raise ValueError("reasoning_effort must be a supported effort value")
        self.reasoning_effort = reasoning_effort
        self.price_in_per_1k = price_in_per_1k
        self.price_out_per_1k = price_out_per_1k
        if client is None:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise LLMError(f"Missing API key: set the {api_key_env} environment variable")
            try:
                from openai import OpenAI

                options: dict[str, Any] = {
                    "api_key": api_key,
                    "max_retries": 0,
                    "timeout": self.timeout_seconds,
                }
                if base_url:
                    options["base_url"] = base_url
                client = OpenAI(**options)
            except ImportError as exc:
                raise LLMError("Install the openai package to use this provider") from exc
        self.client = client

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse:
        try:
            request = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
            if self.send_temperature:
                request["temperature"] = 0
            if self.reasoning_effort is not None:
                request["reasoning_effort"] = self.reasoning_effort
            request[self.max_tokens_parameter] = max_tokens
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            response_obj = getattr(exc, "response", None)
            if _is_retryable(exc):
                raise RetryableError(str(exc), _retry_after(response_obj)) from exc
            raise LLMError(f"OpenAI-compatible request failed: {exc}") from exc

        try:
            text = response.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMError("OpenAI-compatible response did not contain message text") from exc
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cost = None
        if self.price_in_per_1k or self.price_out_per_1k:
            cost = (input_tokens * self.price_in_per_1k + output_tokens * self.price_out_per_1k) / 1000
        finish_reason = getattr(response.choices[0], "finish_reason", None)
        return LLMResponse(text, input_tokens, output_tokens, self.model, cost, str(finish_reason) if finish_reason else None)
