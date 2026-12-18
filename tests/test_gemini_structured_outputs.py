"""
Gemini CodeAgents answer in the {"thought", "code"} JSON schema.

Two contracts are covered here, both credential-free. A Maui engine built on a
Gemini model must turn structured outputs on all the way down to the prompt the
model reads: the engine goes through the shared SmolagentsEngineBase builder,
the one DataChat, the interviewer and the analyst agents all reach. And a
CodeAgent handed a structured reply must run the code it carries, instead of
parsing it as free text. No provider is called: the engine's model is the real
one the factory builds, with LiteLLM's client faked as in
test_cached_token_usage.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest
from smolagents import CodeAgent

import datachat.schema_snapshot_loader as loader
from config import InterviewerConfig
from interviewer.engine import InterviewerEngine
from llm.litellm_factory import build_litellm_model, code_agent_options
from tests.fake_sql_datasource import FakeDatasource

COLUMNS = [
    {"column": "id", "type": "INTEGER", "nullable": False, "primary_key": True},
    {"column": "country", "type": "VARCHAR(2)", "nullable": True, "primary_key": False},
]


@pytest.fixture(autouse=True)
def reset_snapshot_cache():
    loader.invalidate_snapshot()
    yield
    loader.invalidate_snapshot()


# --- the option reaches a real agent ----------------------------------------


def build_engine(provider, configured_model):
    """
    An interviewer engine built through its real __post_init__ on the model the
    factory builds for `provider`, with a real CodeAgent: the agent is the one
    SmolagentsEngineBase._build_agent wires, prompt and tools included.
    """
    model = build_litellm_model(provider=provider, configured_model=configured_model, api_key="k")
    config = InterviewerConfig(
        provider=provider, model=configured_model,
        max_steps=5, max_turns=12, max_notes=3, min_questions=4,
    )
    datasource = FakeDatasource(tables=["orders"], columns=COLUMNS)
    default = lambda title, default_text="", **kwargs: default_text  # noqa: E731
    with patch("interviewer.engine.load_prompt", side_effect=default), \
         patch("datachat.smolagents_base.build_litellm_model", return_value=model), \
         patch("datachat.smolagents_base.sql_datasource.get_datasource", return_value=datasource):
        return InterviewerEngine(api_key="k", user_name="tester", config=config, lang="ENG")


def test_a_gemini_engine_asks_its_model_for_the_structured_object():
    """The whole point: the prompt the Gemini agent sends asks for JSON, not for code tags."""
    engine = build_engine("Google", "gemini-3-pro-preview")
    prompt = engine._agent.system_prompt

    assert '"thought"' in prompt and '"code"' in prompt
    assert "<code>" not in prompt


def test_a_non_gemini_engine_keeps_the_free_text_format():
    prompt = build_engine("Deepinfra", "some/model")._agent.system_prompt

    assert "<code>" in prompt
    assert '"thought"' not in prompt


def test_the_structured_prompt_still_carries_mauis_instructions_and_tools():
    """The structured template is a different prompt: what the engine wires must survive it."""
    engine = build_engine("Google", "gemini-3-pro-preview")
    prompt = engine._agent.system_prompt

    assert engine._instructions in prompt
    assert "record_finding" in prompt


# --- a structured reply is executed -----------------------------------------


def gemini_model(content):
    """
    The factory's Gemini model, answering every call with `content`.

    :return: (model, sent) where `sent` holds the kwargs of the last call made
        to LiteLLM.
    """
    model = build_litellm_model(provider="Google", configured_model="gemini-3-pro-preview", api_key="k")
    sent: dict = {}

    def completion(**kwargs):
        sent.clear()
        sent.update(kwargs)
        return litellm.ModelResponse(
            choices=[{"message": {"role": "assistant", "content": content}}],
            usage=litellm.Usage(prompt_tokens=100, completion_tokens=5),
        )

    model.client = SimpleNamespace(completion=completion)
    return model, sent


def code_step(agent):
    return next(step for step in agent.memory.steps if getattr(step, "code_action", None))


def test_a_structured_reply_is_unpacked_executed_and_answered():
    """The code inside the JSON object runs; the JSON itself never reaches the executor."""
    model, sent = gemini_model(
        json.dumps({"thought": "Sum the two numbers.", "code": "result = 5 + 3\nfinal_answer(result)\n"})
    )
    agent = CodeAgent(tools=[], model=model, max_steps=2, **code_agent_options(model))

    result = agent.run("add 5 and 3", return_full_result=True)

    assert result.output == 8
    assert code_step(agent).code_action == "result = 5 + 3\nfinal_answer(result)\n"
    assert sent["response_format"]["json_schema"]["schema"]["required"] == ["thought", "code"]
