"""DATACHAT_REASONING_EFFORT reaches the DataChat model, and only when set."""

from unittest.mock import patch

import pytest

from datachat.smolagents_engine import SmolagentsEngine


def _model_kwargs(env: dict) -> dict:
    engine = object.__new__(SmolagentsEngine)
    with patch.dict("os.environ", {"DATACHAT_MODEL": "m", "DATACHAT_PROVIDER": "Mistral", **env}, clear=True):
        engine._init_config()
    with patch("datachat.smolagents_engine.build_litellm_model", return_value=object()) as build_model:
        engine._build_model()
    return dict(build_model.call_args.kwargs)


@pytest.mark.parametrize(
    ("env", "expected"),
    [({}, None), ({"DATACHAT_REASONING_EFFORT": "high"}, "high"), ({"DATACHAT_REASONING_EFFORT": "bogus"}, None)],
)
def test_datachat_sends_its_reasoning_effort_only_when_set(env, expected):
    assert _model_kwargs(env)["reasoning_effort"] == expected
