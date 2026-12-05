"""choose_llm() support for OpenAI-/Anthropic-compatible servers."""

import pytest

from infrastructure.ai import choose_llm

_ENV_VARS = (
    "OPENAI_COMPATIBLE_BASE_URL",
    "OPENAI_COMPATIBLE_API_KEY",
    "ANTHROPIC_COMPATIBLE_BASE_URL",
    "ANTHROPIC_COMPATIBLE_API_KEY",
    "ANTHROPIC_MAX_TOKENS",
)


@pytest.fixture
def env(monkeypatch):
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "real-anthropic-key")
    return monkeypatch


def test_openai_compatible_uses_configured_base_url_and_key(env):
    env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://llm.internal:8000/v1")
    env.setenv("OPENAI_COMPATIBLE_API_KEY", "compat-key")

    llm = choose_llm("OpenAICompatible", "Qwen/Qwen3-32B")

    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.openai_api_base == "http://llm.internal:8000/v1"
    assert llm.openai_api_key.get_secret_value() == "compat-key"
    assert llm.model_name == "Qwen/Qwen3-32B"


def test_anthropic_compatible_uses_configured_base_url_and_key(env):
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")
    env.setenv("ANTHROPIC_COMPATIBLE_API_KEY", "compat-key")

    llm = choose_llm("AnthropicCompatible", "some-model")

    assert type(llm).__name__ == "ChatAnthropic"
    assert llm.anthropic_api_url == "https://gateway.internal"
    assert llm.anthropic_api_key.get_secret_value() == "compat-key"


def test_compatible_without_key_sends_placeholder_not_the_vendor_key(env):
    env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")

    llm = choose_llm("OpenAICompatible", "m")

    assert llm.openai_api_key.get_secret_value() == "not-needed"


@pytest.mark.parametrize("provider", ["OpenAICompatible", "AnthropicCompatible"])
def test_compatible_without_base_url_raises_instead_of_falling_back(env, provider):
    with pytest.raises(ValueError, match="_COMPATIBLE_BASE_URL is not set"):
        choose_llm(provider, "m")


def test_explicit_base_url_argument_wins(env):
    llm = choose_llm("OpenAICompatible", "m", base_url="http://override:9000/v1")
    assert llm.openai_api_base == "http://override:9000/v1"


# --- native Anthropic ------------------------------------------------------------


def _payload(llm):
    return {k: v for k, v in llm._get_request_payload("hi").items() if k != "messages"}


@pytest.mark.parametrize("provider", ["Anthropic", "AnthropicCompatible"])
def test_anthropic_request_has_no_seed_and_a_larger_max_tokens(env, provider):
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")

    payload = _payload(choose_llm(provider, "claude-sonnet-5-5"))

    assert "seed" not in payload
    assert payload["max_tokens"] == 8192


def test_anthropic_max_tokens_can_be_overridden(env):
    env.setenv("ANTHROPIC_MAX_TOKENS", "16000")
    assert _payload(choose_llm("Anthropic", "m"))["max_tokens"] == 16000


def test_openai_compatible_still_sends_seed(env):
    env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")
    assert _payload(choose_llm("OpenAICompatible", "m"))["seed"] == 26
