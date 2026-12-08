"""Anthropic Messages API adapter."""

from __future__ import annotations

import os
from typing import Any

from .base import LLMError, LLMResponse, RetryableError
from .openai_compat import _is_retryable, _retry_after


class AnthropicProvider:
    def __init__(
        self,
        *,
        model: str,
        family: str,
        api_key_env: str,
        price_in_per_1k: float = 0.0,
        price_out_per_1k: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self.name = "anthropic"
        self.model = model
        self.family = family
        self.price_in_per_1k = price_in_per_1k
        self.price_out_per_1k = price_out_per_1k
        if client is None:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise LLMError(f"Missing API key: set the {api_key_env} environment variable")
            try:
                from anthropic import Anthropic

                client = Anthropic(api_key=api_key, max_retries=0)
            except ImportError as exc:
                raise LLMError("Install the anthropic package to use this provider") from exc
        self.client = client

    def complete(self, system: str, user: str, *, max_tokens: int = 800) -> LLMResponse:
        try:
            response = self.client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                max_tokens=max_tokens,
            )
        except Exception as exc:
            response_obj = getattr(exc, "response", None)
            if _is_retryable(exc):
                raise RetryableError(str(exc), _retry_after(response_obj)) from exc
            raise LLMError(f"Anthropic request failed: {exc}") from exc

        blocks = getattr(response, "content", None) or []
        text = "".join(str(block.text) for block in blocks if getattr(block, "type", None) == "text")
        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cost = None
        if self.price_in_per_1k or self.price_out_per_1k:
            cost = (input_tokens * self.price_in_per_1k + output_tokens * self.price_out_per_1k) / 1000
        finish_reason = getattr(response, "stop_reason", None)
        return LLMResponse(text, input_tokens, output_tokens, self.model, cost, str(finish_reason) if finish_reason else None)
