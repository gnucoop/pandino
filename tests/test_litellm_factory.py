"""Tests for the LiteLLM model factory shared by the smolagents engines."""

from llm.litellm_factory import build_litellm_model


def test_mistral_greedy_sampling_sends_top_p_1():
    """Mistral refuses temperature 0 unless top_p is 1 (error 3054 on newer models)."""
    model = build_litellm_model(provider="Mistral", configured_model="mistral-large-4", api_key="k")

    assert model.model_id == "mistral/mistral-large-4"
    assert model.kwargs == {"temperature": 0.0, "top_p": 1.0}


def test_mistral_sampling_above_zero_leaves_top_p_alone():
    model = build_litellm_model(
        provider="Mistral", configured_model="mistral-large-4", api_key="k", temperature=0.7
    )
    assert "top_p" not in model.kwargs


def test_other_providers_keep_their_request_unchanged():
    model = build_litellm_model(provider="Deepinfra", configured_model="some/model", api_key="k")
    assert model.kwargs == {"temperature": 0.0}


def test_timeout_and_retries_reach_the_model_only_when_given():
    model = build_litellm_model(
        provider="Deepinfra", configured_model="some/model", api_key="k", timeout=180, num_retries=2
    )
    assert model.kwargs == {"temperature": 0.0, "timeout": 180, "num_retries": 2}


# --- OpenAI-/Anthropic-compatible providers ---------------------------------

import pytest


@pytest.fixture
def no_compatible_env(monkeypatch):
    for var in (
        "OPENAI_COMPATIBLE_BASE_URL",
        "OPENAI_COMPATIBLE_API_KEY",
        "ANTHROPIC_COMPATIBLE_BASE_URL",
        "ANTHROPIC_COMPATIBLE_API_KEY",
        "ANTHROPIC_MAX_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "provider, prefix, url_var, key_var",
    [
        ("OpenAICompatible", "openai", "OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"),
        ("AnthropicCompatible", "anthropic", "ANTHROPIC_COMPATIBLE_BASE_URL", "ANTHROPIC_COMPATIBLE_API_KEY"),
    ],
)
def test_compatible_provider_uses_vendor_prefix_and_configured_base_url(
    no_compatible_env, provider, prefix, url_var, key_var
):
    no_compatible_env.setenv(url_var, "http://llm.internal:8000/v1/")
    no_compatible_env.setenv(key_var, "compat-key")

    model = build_litellm_model(provider=provider, configured_model="Qwen/Qwen3-32B")

    assert model.model_id == f"{prefix}/Qwen/Qwen3-32B"
    assert model.api_base == "http://llm.internal:8000/v1"
    assert model.api_key == "compat-key"
    assert model.kwargs == {"temperature": 0.0}


@pytest.mark.parametrize("provider", ["OpenAICompatible", "AnthropicCompatible"])
def test_compatible_provider_without_base_url_never_falls_back_to_the_vendor(
    no_compatible_env, provider
):
    # Even with the vendor's real key present, a missing base URL must fail.
    no_compatible_env.setenv("OPENAI_API_KEY", "real-openai-key")
    no_compatible_env.setenv("ANTHROPIC_API_KEY", "real-anthropic-key")

    with pytest.raises(ValueError, match="_COMPATIBLE_BASE_URL is not set"):
        build_litellm_model(provider=provider, configured_model="m", api_key="k")


def test_compatible_provider_without_key_sends_a_placeholder_not_the_vendor_key(
    no_compatible_env,
):
    no_compatible_env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")
    no_compatible_env.setenv("OPENAI_API_KEY", "real-openai-key")

    model = build_litellm_model(provider="OpenAICompatible", configured_model="m")

    assert model.api_key == "not-needed"


def test_compatible_provider_with_temperature_zero_does_not_get_mistral_top_p(
    no_compatible_env,
):
    no_compatible_env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")
    model = build_litellm_model(provider="OpenAICompatible", configured_model="m", api_key="k")
    assert "top_p" not in model.kwargs


def test_native_providers_still_get_no_api_base():
    model = build_litellm_model(provider="OpenAI", configured_model="gpt-4.1", api_key="k")
    assert model.model_id == "openai/gpt-4.1"
    assert model.api_base is None


# --- Anthropic max_tokens ------------------------------------------------------


@pytest.mark.parametrize("provider", ["Anthropic", "AnthropicCompatible"])
@pytest.mark.parametrize("raw", [None, "", "0", "-5", "lots"])
def test_unset_or_invalid_anthropic_max_tokens_sends_none(no_compatible_env, provider, raw):
    """Maui pins no limit of its own: the argument is absent, not None."""
    no_compatible_env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")
    if raw is not None:
        no_compatible_env.setenv("ANTHROPIC_MAX_TOKENS", raw)

    model = build_litellm_model(provider=provider, configured_model="claude-sonnet-5-5", api_key="k")

    assert "max_tokens" not in model.kwargs


@pytest.mark.parametrize("provider", ["Anthropic", "AnthropicCompatible"])
def test_a_configured_anthropic_max_tokens_is_sent(no_compatible_env, provider):
    no_compatible_env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")
    no_compatible_env.setenv("ANTHROPIC_MAX_TOKENS", "16000")

    model = build_litellm_model(provider=provider, configured_model="m", api_key="k")

    assert model.kwargs["max_tokens"] == 16000


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        # A model LiteLLM knows: its own maximum output.
        ("claude-sonnet-4-5", 64000),
        # A gateway's own model name, absent from LiteLLM's cost map.
        ("Qwen/Qwen3-32B", 128000),
    ],
)
def test_litellm_fills_in_a_limit_when_maui_sends_none(model_name, expected):
    """What delegating costs: LiteLLM picks the limit, and it is never missing."""
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    assert AnthropicConfig.get_max_tokens_for_model(model_name, "anthropic") == expected


def test_other_providers_get_no_max_tokens(no_compatible_env):
    no_compatible_env.setenv("ANTHROPIC_MAX_TOKENS", "16000")
    for provider in ("OpenAI", "Deepinfra", "Mistral"):
        model = build_litellm_model(provider=provider, configured_model="m", api_key="k")
        assert "max_tokens" not in model.kwargs, provider


def test_google_uses_litellms_gemini_prefix_and_google_api_key(monkeypatch):
    """LiteLLM refuses "google/..."; Google AI Studio is its "gemini" provider."""
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    model = build_litellm_model(provider="Google", configured_model="gemini-2.5-flash")

    assert model.model_id == "gemini/gemini-2.5-flash"
    assert model.api_key == "google-key"
    assert model.kwargs == {"temperature": 0.0}


def test_the_google_model_id_resolves_to_litellms_gemini_provider():
    import litellm

    model = build_litellm_model(provider="Google", configured_model="gemini-2.5-flash", api_key="k")

    assert litellm.get_llm_provider(model.model_id)[1] == "gemini"


def test_gemini_as_a_provider_name_keeps_working(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")

    model = build_litellm_model(provider="Gemini", configured_model="gemini-2.5-flash")

    assert model.model_id == "gemini/gemini-2.5-flash"
    assert model.api_key == "gemini-key"


def test_gemini_code_agents_use_structured_outputs():
    """Gemini 4 returns MALFORMED_FUNCTION_CALL / no text for free-text CodeAgent steps."""
    from llm.litellm_factory import code_agent_options

    for provider, model_name in (("Google", "gemini-4-hydrogen"), ("Gemini", "gemini-2.5-flash")):
        model = build_litellm_model(provider=provider, configured_model=model_name, api_key="k")
        assert code_agent_options(model) == {"use_structured_outputs_internally": True}, provider

    class _Vertex:
        model_id = "vertex_ai/gemini-4-neon"

    assert code_agent_options(_Vertex()) == {"use_structured_outputs_internally": True}


def test_other_code_agents_keep_the_free_text_format():
    from llm.litellm_factory import code_agent_options

    for provider, model_name in (("Mistral", "mistral-large-latest"), ("Anthropic", "claude-sonnet-5-5"), ("OpenAI", "gpt-5")):
        model = build_litellm_model(provider=provider, configured_model=model_name, api_key="k")
        assert code_agent_options(model) == {}, provider
    assert code_agent_options(object()) == {}


def test_a_gemini_code_agent_is_built_with_structured_outputs():
    from smolagents import CodeAgent

    from llm.litellm_factory import code_agent_options

    model = build_litellm_model(provider="Google", configured_model="gemini-4-hydrogen", api_key="k")
    agent = CodeAgent(tools=[], model=model, **code_agent_options(model))

    assert agent._use_structured_outputs_internally is True


def test_reasoning_effort_is_not_sent_by_default():
    model = build_litellm_model(provider="Mistral", configured_model="deepseek-v4-1-flash-1017", api_key="k")
    assert "reasoning_effort" not in model.kwargs


def test_reasoning_effort_reaches_the_model_and_keeps_mistral_sampling():
    model = build_litellm_model(
        provider="Mistral", configured_model="deepseek-v4-1-flash-1017", api_key="k", reasoning_effort="high"
    )
    assert model.kwargs == {"temperature": 0.0, "top_p": 1.0, "reasoning_effort": "high"}


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        ("Anthropic", "claude-sonnet-4-5"),
        ("OpenAI", "gpt-5"),
        # A compatible gateway speaks the same API and LiteLLM applies the same
        # rule to it: the suppression follows the routing prefix, not the name.
        ("AnthropicCompatible", "claude-sonnet-4-5"),
        ("OpenAICompatible", "gpt-5"),
    ],
)
def test_thinking_anthropic_and_openai_models_get_no_temperature(
    no_compatible_env, provider, model_name
):
    no_compatible_env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://llm.internal:8000/v1")
    no_compatible_env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")

    model = build_litellm_model(provider=provider, configured_model=model_name, api_key="k", reasoning_effort="high")
    assert "temperature" not in model.kwargs
    assert model.kwargs["reasoning_effort"] == "high"


@pytest.mark.parametrize("provider", ["Anthropic", "OpenAI", "AnthropicCompatible", "OpenAICompatible"])
def test_reasoning_effort_none_keeps_the_temperature(no_compatible_env, provider):
    no_compatible_env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://llm.internal:8000/v1")
    no_compatible_env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")

    model = build_litellm_model(
        provider=provider, configured_model="claude-sonnet-4-5", api_key="k", reasoning_effort="none"
    )
    assert model.kwargs["temperature"] == 0.0


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [("Deepinfra", "Qwen/Qwen3-32B"), ("Groq", "qwen/qwen3-32b"), ("OpenAI", "gpt-4.1")],
)
def test_reasoning_effort_on_a_provider_without_it_fails_at_build(provider, model_name):
    with pytest.raises(ValueError, match="not supported"):
        build_litellm_model(provider=provider, configured_model=model_name, api_key="k", reasoning_effort="high")
