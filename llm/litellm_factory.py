import os
from dataclasses import dataclass
from typing import Optional

from smolagents import LiteLLMModel

from llm.cached_usage import CachedTokenUsage, cache_token_counts


# Maui provider names whose LiteLLM prefix is not their lowercased name.
# "Google" is Google AI Studio (the Gemini API, key in GOOGLE_API_KEY), the
# same service LangChain's ChatGoogleGenerativeAI uses under that name;
# LiteLLM calls it "gemini" and refuses "google/...".
LITELLM_PROVIDER_PREFIXES: dict[str, str] = {
    "Google": "gemini",
}


def code_agent_options(model: object) -> dict:
    """
    Extra CodeAgent(...) options for the model the agent runs on.

    Gemini (Google AI Studio and Vertex AI) gets use_structured_outputs_internally:
    the model then answers in a JSON schema ({"thought", "code"}) instead of free
    text. Without it, Gemini 4 models read the tools listed in the CodeAgent prompt
    as functions to call natively; none are declared to the API, so Gemini ends the
    turn with MALFORMED_FUNCTION_CALL (or a bare tool call) and no text, which
    LiteLLM reports as an ordinary stop with content None, and smolagents fails the
    step with "Error in code parsing". Google's Gemini 4 migration notes recommend
    structured outputs for exactly this. Other providers keep the free-text format.
    """
    model_id = str(getattr(model, "model_id", "") or "").lower()
    if model_id.startswith("gemini/") or (
        model_id.startswith("vertex_ai/") and "gemini" in model_id
    ):
        return {"use_structured_outputs_internally": True}
    return {}


@dataclass(frozen=True)
class LiteLLMConfig:
    provider: str
    configured_model: str
    temperature: float = 0.0


class CachedUsageLiteLLMModel(LiteLLMModel):
    """
    LiteLLMModel whose replies also count the input tokens read from and
    written to the provider's prompt cache.

    smolagents keeps the full LiteLLM response on ``ChatMessage.raw`` but
    reduces ``token_usage`` to input/output totals. This puts a
    ``CachedTokenUsage`` there instead, so every agent step (and every direct
    ``generate()`` call, such as a DataChat tool's) carries the cache counts.
    The input/output totals are unchanged.

    Streaming (``generate_stream``) is not covered: no Maui agent streams.
    """

    def generate(self, *args, **kwargs):
        message = super().generate(*args, **kwargs)
        usage = getattr(getattr(message, "raw", None), "usage", None)
        token_usage = getattr(message, "token_usage", None)
        if token_usage is not None and usage is not None:
            cache_read, cache_write = cache_token_counts(usage)
            message.token_usage = CachedTokenUsage(
                input_tokens=token_usage.input_tokens,
                output_tokens=token_usage.output_tokens,
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            )
        return message


def build_litellm_model(
    *,
    provider: str,
    configured_model: str,
    temperature: float = 0.0,
    api_key: Optional[str] = None,
    timeout: Optional[float] = None,
    num_retries: Optional[int] = None,
    reasoning_effort: Optional[str] = None,
) -> CachedUsageLiteLLMModel:
    """
    Build a CachedUsageLiteLLMModel using Maui's provider->envvar convention.

    - model_id_for_llm must be: "{provider_lower}/{configured_model}", except
      for the providers in LITELLM_PROVIDER_PREFIXES ("Google" ->
      "gemini/..."), and for the compatible providers (config.COMPATIBLE_PROVIDERS), which use the
      LiteLLM prefix of the API they speak ("openai/..." or "anthropic/...")
      and send to their configured base URL. A compatible provider with no
      base URL raises ValueError: it never falls back to the vendor's own API.
    - api_key: explicit key to use. When None, the key is resolved from the
      environment via PROVIDER_API_KEY_MAP (imported from config) or the
      fallback pattern "{PROVIDER}_API_KEY". Compatible providers may have no
      key; a placeholder is sent instead.
    - timeout / num_retries: per-call limit in seconds, and how many times
      LiteLLM re-sends a call that timed out or failed to connect. Left to
      LiteLLM's defaults when None.
    - reasoning_effort: sent as LiteLLM's reasoning_effort on every call when
      set (see config.REASONING_EFFORTS); when None nothing is sent and the
      model runs with its provider's default. That default is the provider's,
      not the model's: DeepSeek V4.1 Flash thinks by default on DeepSeek's API
      but not on Mistral's, where it reasons only when reasoning_effort is sent.
      Which values a model accepts is the provider's call too (GLM on Mistral
      refuses "none"); a refused value fails the call, it is not dropped.
    """
    provider_clean = (provider or "").strip()
    model_clean = (configured_model or "").strip()

    if not provider_clean:
        raise ValueError("provider is empty")
    if not model_clean:
        raise ValueError("configured_model is empty")

    from config import (
        COMPATIBLE_PROVIDER_NO_KEY,
        COMPATIBLE_PROVIDERS,
        PROVIDER_API_KEY_MAP,
        anthropic_max_tokens,
        resolve_compatible_base_url,
    )

    compatible = provider_clean in COMPATIBLE_PROVIDERS

    env_var_name: Optional[str] = None
    if api_key is None:
        env_var_name = PROVIDER_API_KEY_MAP.get(provider_clean, f"{provider_clean.upper()}_API_KEY")
        api_key = os.getenv(env_var_name)

    if not api_key:
        if not compatible:
            raise ValueError(f"API key not found in env var: {env_var_name}")
        # Self-hosted compatible servers often take no key.
        api_key = COMPATIBLE_PROVIDER_NO_KEY

    extra: dict = {}
    if compatible:
        litellm_prefix = COMPATIBLE_PROVIDERS[provider_clean][0]
        model_id_for_llm = f"{litellm_prefix}/{model_clean}"
        extra["api_base"] = resolve_compatible_base_url(provider_clean)
    else:
        litellm_prefix = LITELLM_PROVIDER_PREFIXES.get(provider_clean, provider_clean.lower())
        model_id_for_llm = f"{litellm_prefix}/{model_clean}"
    if model_id_for_llm.startswith("anthropic/"):
        # Anthropic requires max_tokens. Sent only when ANTHROPIC_MAX_TOKENS pins
        # it; otherwise LiteLLM fills in the model's own maximum output.
        max_tokens = anthropic_max_tokens()
        if max_tokens is not None:
            extra["max_tokens"] = max_tokens

    # Mistral treats temperature 0 as greedy sampling and then requires top_p == 1;
    # newer models (e.g. mistral-large-4) default top_p to something else when it is
    # omitted, and the request is refused. Other providers keep today's request: some
    # refuse temperature and top_p together.
    if provider_clean.lower() == "mistral":
        extra["api_base"] = "https://api.eu.mistral.ai"
        if temperature == 0:
            extra["top_p"] = 1.0
    if timeout is not None:
        extra["timeout"] = timeout
    if num_retries is not None:
        extra["num_retries"] = num_retries

    sampling: dict = {"temperature": temperature}
    if reasoning_effort:
        _check_reasoning_effort_supported(litellm_prefix, model_clean, reasoning_effort)
        extra["reasoning_effort"] = reasoning_effort
        # The Anthropic and OpenAI APIs take only their default temperature (1)
        # while the model thinks, and refuse the call otherwise: leave it unset.
        # Keyed on the routing prefix, so a compatible gateway speaking either
        # API is covered too: LiteLLM applies the same rule to it.
        if reasoning_effort != "none" and litellm_prefix in ("anthropic", "openai"):
            sampling = {}

    return CachedUsageLiteLLMModel(
        model_id=model_id_for_llm,
        api_key=api_key,
        **sampling,
        **extra,
    )


def _check_reasoning_effort_supported(
    litellm_prefix: str, model: str, reasoning_effort: str
) -> None:
    """
    Refuse a reasoning_effort LiteLLM would refuse on every call.

    LiteLLM translates reasoning_effort per provider (Mistral and OpenRouter pass
    it on, DeepSeek sends thinking, Anthropic and Gemini a thinking budget, Ollama
    think), but raises UnsupportedParamsError at each call for providers and
    models without it (e.g. DeepInfra, Groq, gpt-4.1). Raising here makes the
    engine fail at start-up with the reason logged, instead of at every step.
    """
    import litellm

    supported = litellm.get_supported_openai_params(
        model=model, custom_llm_provider=litellm_prefix
    ) or []
    if "reasoning_effort" not in supported:
        raise ValueError(
            f"reasoning_effort={reasoning_effort!r} is not supported by "
            f"{litellm_prefix}/{model}: leave the *_REASONING_EFFORT setting empty for this model"
        )
