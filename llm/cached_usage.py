"""
Prompt-cache token counts, carried from LiteLLM responses to Usage rows.

Providers bill input tokens read from their prompt cache at a fraction of the
normal input price, and some (Anthropic) bill tokens written to the cache at a
premium. LiteLLM reports both on every response, but smolagents keeps only the
input/output totals. ``CachedTokenUsage`` keeps them on each model call, and
``sum_cache_tokens`` adds them up over an agent run's steps.

Both counts are subsets of the input total: LiteLLM's ``prompt_tokens``
already includes cached reads and cache writes, for every provider.
"""

from dataclasses import dataclass
from typing import Any, Iterable

from smolagents.monitoring import TokenUsage

__all__ = [
    "CachedTokenUsage",
    "cache_token_counts",
    "sum_cache_tokens",
]


@dataclass
class CachedTokenUsage(TokenUsage):
    """smolagents' TokenUsage, plus the input tokens read from and written to the prompt cache."""

    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _count(value: Any) -> int:
    """A token count as a non-negative int; 0 for anything else (None, bools, junk)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def cache_token_counts(usage: Any) -> tuple[int, int]:
    """
    (cache read, cache write) input tokens of one LiteLLM ``usage`` object.

    LiteLLM normalizes every provider to ``prompt_tokens_details.cached_tokens``
    and ``prompt_tokens_details.cache_creation_tokens``; the Anthropic-style
    top-level ``cache_read_input_tokens`` / ``cache_creation_input_tokens`` are
    the fallback. Missing fields count as 0.
    """
    details = _field(usage, "prompt_tokens_details")
    read = _count(_field(details, "cached_tokens")) or _count(_field(usage, "cache_read_input_tokens"))
    write = _count(_field(details, "cache_creation_tokens")) or _count(
        _field(usage, "cache_creation_input_tokens")
    )
    return read, write


def sum_cache_tokens(steps: Iterable[Any]) -> tuple[int, int]:
    """
    (cache read, cache write) input tokens over an agent run's steps.

    Takes the memory steps themselves or their serialized form (a RunResult's
    ``steps`` are dicts), so it reads the same steps smolagents sums its own
    input/output totals from. Steps without cache counts add 0.
    """
    read = write = 0
    for step in steps or ():
        usage = _field(step, "token_usage")
        read += _count(_field(usage, "cache_read_tokens"))
        write += _count(_field(usage, "cache_write_tokens"))
    return read, write
