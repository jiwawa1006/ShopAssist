"""Construct the selected LLM provider from the generator settings."""

from __future__ import annotations

from typing import Any

from .anthropic_provider import AnthropicProvider
from .base import LLMError, LLMProvider, RetryingProvider
from .mock import RuleMock
from .openai_compat import OpenAICompatProvider


def make_provider(
    config: dict[str, Any],
    *,
    client: Any | None = None,
    sleep=None,
    clock=None,
) -> LLMProvider:
    """Build mock, OpenAI-compatible, or Anthropic provider.

    Real provider credentials are read from the environment variable named by
    ``api_key_env``. The key itself is never copied into returned config data.
    ``client`` exists for offline adapter tests; production callers omit it.
    """
    provider = str(config.get("provider", "")).lower()
    model = str(config.get("model", ""))
    family = str(config.get("family", ""))
    if not model or not family:
        raise LLMError("Provider settings must include model and family")
    if provider == "mock":
        return RuleMock(model=model, family=family)

    api_key_env = str(config.get("api_key_env", ""))
    if not api_key_env:
        raise LLMError("Provider settings must include api_key_env")
    price_in = float(config.get("price_in_per_1k", 0.0))
    price_out = float(config.get("price_out_per_1k", 0.0))
    if provider in {"openai_compat", "openai-compatible"}:
        inner: LLMProvider = OpenAICompatProvider(
            model=model,
            family=family,
            api_key_env=api_key_env,
            base_url=str(config.get("base_url", "")),
            max_tokens_parameter=str(config.get("max_tokens_parameter", "max_completion_tokens")),
            send_temperature=bool(config.get("send_temperature", True)),
            reasoning_effort=config.get("reasoning_effort"),
            timeout_seconds=float(config.get("timeout_seconds", 60.0)),
            price_in_per_1k=price_in,
            price_out_per_1k=price_out,
            client=client,
        )
    elif provider == "anthropic":
        inner = AnthropicProvider(
            model=model,
            family=family,
            api_key_env=api_key_env,
            price_in_per_1k=price_in,
            price_out_per_1k=price_out,
            client=client,
        )
    else:
        raise LLMError(f"Unsupported LLM provider: {provider}")

    retry_options: dict[str, Any] = {
        "max_retries": int(config.get("max_retries", 4)),
        "base_delay": float(config.get("base_delay", 1.0)),
        "min_interval": float(config.get("min_interval", 0.5)),
    }
    if sleep is not None:
        retry_options["sleep"] = sleep
    if clock is not None:
        retry_options["clock"] = clock
    return RetryingProvider(inner, **retry_options)
