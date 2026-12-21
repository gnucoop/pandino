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
def test_anthropic_request_has_no_seed(env, provider):
    """Anthropic's API has no seed parameter; sending one is refused."""
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")

    assert "seed" not in _payload(choose_llm(provider, "claude-sonnet-5-5"))


@pytest.mark.parametrize("provider", ["Anthropic", "AnthropicCompatible"])
@pytest.mark.parametrize("raw", [None, "", "0", "-5", "lots"])
def test_unset_or_invalid_anthropic_max_tokens_leaves_the_library_in_charge(
    env, provider, raw
):
    """Maui pins no limit: ChatAnthropic fills in the model's own maximum output."""
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")
    if raw is not None:
        env.setenv("ANTHROPIC_MAX_TOKENS", raw)

    # claude-sonnet-4-5 is in langchain-anthropic's model profiles (64000); a
    # gateway's own model name is not, and falls back to 4096.
    assert _payload(choose_llm(provider, "claude-sonnet-4-5"))["max_tokens"] == 64000
    assert _payload(choose_llm(provider, "Qwen/Qwen3-32B"))["max_tokens"] == 4096


@pytest.mark.parametrize("provider", ["Anthropic", "AnthropicCompatible"])
def test_a_configured_anthropic_max_tokens_is_sent(env, provider):
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", "https://gateway.internal")
    env.setenv("ANTHROPIC_MAX_TOKENS", "16000")

    assert _payload(choose_llm(provider, "claude-sonnet-4-5"))["max_tokens"] == 16000


def test_openai_compatible_still_sends_seed(env):
    env.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://localhost:8000/v1")
    assert _payload(choose_llm("OpenAICompatible", "m"))["seed"] == 26


# --- request-path contract -------------------------------------------------------
#
# The two base URLs follow different conventions, and the difference is only
# visible in the request a client actually sends: the OpenAI clients append
# /chat/completions to the configured base (so it must carry /v1), while the
# Anthropic clients append /v1/messages (so it must not). A base URL on the
# wrong convention reaches the server as /v1/v1/messages and fails with a bare
# 404. These tests pin that contract for both model-construction paths against
# a loopback server; they assert the path only, and add no normalisation.

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from llm.litellm_factory import build_litellm_model

_OPENAI_REPLY = {
    "id": "c",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

_ANTHROPIC_REPLY = {
    "id": "x",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.fixture
def capture_server():
    """A loopback HTTP server that records the path of each POST it answers.

    Yields (base_url, paths); the reply body is set per test before the call.
    """
    paths: list[str] = []
    reply: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - BaseHTTPRequestHandler's name
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            paths.append(self.path)
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence the default stderr logging
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", paths, reply
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compatible_request_paths(env, capture_server):
    """Both paths append /chat/completions to a base URL that carries /v1."""
    base, paths, reply = capture_server
    reply.update(_OPENAI_REPLY)
    env.setenv("OPENAI_COMPATIBLE_BASE_URL", f"{base}/v1")

    choose_llm("OpenAICompatible", "m").invoke("hi")
    build_litellm_model(provider="OpenAICompatible", configured_model="m").generate(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    )

    assert paths == ["/v1/chat/completions", "/v1/chat/completions"]


def test_anthropic_compatible_request_paths(env, capture_server):
    """Both paths append /v1/messages to a base URL that carries no /v1."""
    base, paths, reply = capture_server
    reply.update(_ANTHROPIC_REPLY)
    env.setenv("ANTHROPIC_COMPATIBLE_BASE_URL", base)

    choose_llm("AnthropicCompatible", "m").invoke("hi")
    build_litellm_model(provider="AnthropicCompatible", configured_model="m").generate(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    )

    assert paths == ["/v1/messages", "/v1/messages"]
