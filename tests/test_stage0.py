from shopassist.config import load_config
from shopassist.types import Chunk, HandoffReason, Route, Status


def test_stage0_shared_types_are_available():
    chunk = Chunk("returns#s01", "returns", "1", "Returns", "Eligibility", "Seven days")

    assert Status.ANSWERED.value == "ANSWERED"
    assert Route.RETRIEVE.value == "RETRIEVE"
    assert HandoffReason.USER_REQUEST.value == "USER_REQUEST"
    assert chunk.index_text == "Returns Eligibility Seven days"


def test_stage0_example_settings_load_without_resolving_api_keys(monkeypatch):
    monkeypatch.setenv("GEN_API_KEY", "test-secret-value")
    config = load_config("config/settings.example.toml")

    assert config.generator["api_key_env"] == "GEN_API_KEY"
    assert "test-secret-value" not in repr(config)
    assert config.retrieval["mode"] == "hybrid"
