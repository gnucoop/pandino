import os
from dataclasses import dataclass
from typing import Optional

from smolagents import LiteLLMModel

from llm.cached_usage import CachedTokenUsage, cache_token_counts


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
) -> CachedUsageLiteLLMModel:
    """
    Build a CachedUsageLiteLLMModel using Maui's provider->envvar convention.

    - model_id_for_llm must be: "{provider_lower}/{configured_model}"
    - api_key: explicit key to use. When None, the key is resolved from the
      environment via PROVIDER_API_KEY_MAP (imported from config) or the
      fallback pattern "{PROVIDER}_API_KEY".
    - timeout / num_retries: per-call limit in seconds, and how many times
      LiteLLM re-sends a call that timed out or failed to connect. Left to
      LiteLLM's defaults when None.
    """
    provider_clean = (provider or "").strip()
    model_clean = (configured_model or "").strip()

    if not provider_clean:
        raise ValueError("provider is empty")
    if not model_clean:
        raise ValueError("configured_model is empty")

    env_var_name: Optional[str] = None
    if api_key is None:
        from config import PROVIDER_API_KEY_MAP
        env_var_name = PROVIDER_API_KEY_MAP.get(provider_clean, f"{provider_clean.upper()}_API_KEY")
        api_key = os.getenv(env_var_name)

    if not api_key:
        raise ValueError(f"API key not found in env var: {env_var_name}")

    model_id_for_llm = f"{provider_clean.lower()}/{model_clean}"

    extra: dict = {}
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

    return CachedUsageLiteLLMModel(
        model_id=model_id_for_llm,
        api_key=api_key,
        temperature=temperature,
        **extra,
    )
