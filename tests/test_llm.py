from types import SimpleNamespace

import pytest

from shopassist.llm.anthropic_provider import AnthropicProvider
from shopassist.llm.base import LLMError, LLMResponse, RetryableError, RetryingProvider
from shopassist.llm.factory import make_provider
from shopassist.llm.mock import RuleMock, ScriptedMock
from shopassist.llm.openai_compat import OpenAICompatProvider


def test_scripted_mock_records_prompt_and_returns_scripted_text():
    mock = ScriptedMock(["ok"])

    response = mock.complete("system", "question", max_tokens=123)

    assert response.text == "ok"
    assert mock.calls[0].system == "system"
    assert mock.calls[0].user == "question"
    assert mock.calls[0].max_tokens == 123


def test_retrying_provider_retries_with_exponential_backoff():
    now = [0.0]
    delays = []

    def sleep(seconds):
        delays.append(seconds)
        now[0] += seconds

    class Flaky:
        name, model, family = "test", "test-model", "test"

        def __init__(self):
            self.calls = 0

        def complete(self, system, user, *, max_tokens=800):
            self.calls += 1
            if self.calls < 3:
                raise RetryableError("busy")
            return LLMResponse("done", model=self.model)

    inner = Flaky()
    provider = RetryingProvider(inner, max_retries=2, sleep=sleep, clock=lambda: now[0])

    assert provider.complete("s", "u").text == "done"
    assert inner.calls == 3
    assert delays == [1.0, 2.0]


def test_retry_after_is_respected_and_retries_exhaust_to_llm_error():
    now = [0.0]
    delays = []

    def sleep(seconds):
        delays.append(seconds)
        now[0] += seconds

    class AlwaysBusy:
        name, model, family = "test", "test-model", "test"

        def complete(self, system, user, *, max_tokens=800):
            raise RetryableError("busy", retry_after=3.0)

    provider = RetryingProvider(AlwaysBusy(), max_retries=1, sleep=sleep, clock=lambda: now[0])
    with pytest.raises(LLMError, match="Retries exhausted"):
        provider.complete("s", "u")
    assert delays == [3.0]


def test_retrying_provider_enforces_minimum_interval_between_calls():
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    class Fast:
        name, model, family = "test", "test-model", "test"

        def complete(self, system, user, *, max_tokens=800):
            return LLMResponse("ok")

    provider = RetryingProvider(Fast(), min_interval=0.5, sleep=sleep, clock=lambda: now[0])
    provider.complete("s", "one")
    provider.complete("s", "two")
    assert sleeps == [0.5]


def _openai_response(text="answer", prompt=11, completion=7):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


def test_openai_compatible_adapter_sends_temperature_zero_and_accounts_tokens():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return _openai_response()

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAICompatProvider(
        model="chat-test",
        family="openai-test",
        api_key_env="GEN_API_KEY",
        base_url="https://example.invalid/v1",
        price_in_per_1k=0.002,
        price_out_per_1k=0.004,
        client=client,
    )

    response = provider.complete("rules", "question", max_tokens=321)

    assert calls[0]["model"] == "chat-test"
    assert calls[0]["temperature"] == 0
    assert calls[0]["max_completion_tokens"] == 321
    assert response.input_tokens == 11 and response.output_tokens == 7
    assert response.cost == pytest.approx((11 * 0.002 + 7 * 0.004) / 1000)


def test_openai_adapter_can_omit_temperature_for_models_that_reject_it():
    calls = []
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: (calls.append(kwargs) or _openai_response()))
        )
    )
    provider = OpenAICompatProvider(
        model="reasoning-model", family="openai-reasoning", api_key_env="K", send_temperature=False, client=client
    )
    provider.complete("s", "u")
    assert "temperature" not in calls[0]


def test_openai_adapter_can_set_reasoning_effort_for_temperature_compatible_model():
    calls = []
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: (calls.append(kwargs) or _openai_response()))))
    provider = OpenAICompatProvider(model="gpt-6-luna", family="openai", api_key_env="K", reasoning_effort="none", client=client)
    provider.complete("s", "u")
    assert calls[0]["reasoning_effort"] == "none"
    assert calls[0]["temperature"] == 0


def test_openai_adapter_supports_legacy_compatible_token_limit_parameter():
    calls = []
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: (calls.append(kwargs) or _openai_response()))
        )
    )
    provider = OpenAICompatProvider(
        model="compatible-model",
        family="compatible",
        api_key_env="K",
        max_tokens_parameter="max_tokens",
        client=client,
    )
    provider.complete("s", "u", max_tokens=99)
    assert calls[0]["max_tokens"] == 99
    assert "max_completion_tokens" not in calls[0]


def test_unpriced_provider_response_has_unknown_cost_not_zero():
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: _openai_response())))
    provider = OpenAICompatProvider(model="m", family="f", api_key_env="K", client=client)
    assert provider.complete("s", "u").cost is None


def test_anthropic_adapter_maps_system_and_message_fields():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="answer")],
            usage=SimpleNamespace(input_tokens=4, output_tokens=2),
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    provider = AnthropicProvider(model="claude-test", family="anthropic-test", api_key_env="GEN_API_KEY", client=client)
    response = provider.complete("rules", "question", max_tokens=88)

    assert calls[0]["system"] == "rules"
    assert calls[0]["messages"] == [{"role": "user", "content": "question"}]
    assert calls[0]["max_tokens"] == 88
    assert "temperature" not in calls[0]
    assert (response.input_tokens, response.output_tokens) == (4, 2)


@pytest.mark.parametrize("adapter", ["openai", "anthropic"])
def test_real_adapters_mark_rate_limits_retryable(adapter):
    class RateLimitError(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"Retry-After": "2.5"})

    def fail(**kwargs):
        raise RateLimitError("rate limited")

    client = (
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
        if adapter == "openai"
        else SimpleNamespace(messages=SimpleNamespace(create=fail))
    )
    provider = (
        OpenAICompatProvider(model="m", family="f", api_key_env="K", client=client)
        if adapter == "openai"
        else AnthropicProvider(model="m", family="f", api_key_env="K", client=client)
    )
    with pytest.raises(RetryableError) as caught:
        provider.complete("s", "u")
    assert caught.value.retry_after == 2.5


@pytest.mark.parametrize("adapter", ["openai", "anthropic"])
def test_real_adapters_mark_sdk_timeouts_retryable(adapter):
    class APITimeoutError(Exception):
        pass

    def fail(**kwargs):
        raise APITimeoutError("timed out")

    client = (
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail)))
        if adapter == "openai"
        else SimpleNamespace(messages=SimpleNamespace(create=fail))
    )
    provider = (
        OpenAICompatProvider(model="m", family="f", api_key_env="K", client=client)
        if adapter == "openai"
        else AnthropicProvider(model="m", family="f", api_key_env="K", client=client)
    )
    with pytest.raises(RetryableError):
        provider.complete("s", "u")


@pytest.mark.parametrize(
    ("provider_name", "expected"),
    [("mock", RuleMock), ("openai_compat", RetryingProvider), ("anthropic", RetryingProvider)],
)
def test_nfr02_factory_switches_provider_from_settings(provider_name, expected):
    class FakeClient:
        pass

    config = {
        "provider": provider_name,
        "model": "model-x",
        "family": f"family-{provider_name}",
        "api_key_env": "GEN_API_KEY",
    }
    provider = make_provider(config, client=FakeClient()) if provider_name != "mock" else make_provider(config)

    assert isinstance(provider, expected)
    assert provider.model == "model-x"


def test_real_provider_requires_environment_key_without_printing_it(monkeypatch):
    monkeypatch.delenv("SHOPASSIST_TEST_KEY", raising=False)
    with pytest.raises(LLMError, match="SHOPASSIST_TEST_KEY"):
        OpenAICompatProvider(model="x", family="x", api_key_env="SHOPASSIST_TEST_KEY")
