"""Contract tests for ``usage.recording.record_run_token_consumption``.

The run writer shares the primary token writer's persistence path; these
tests pin what differs - it works outside any request, writes the run's own
duration instead of registering the row, and takes the source from the
user's row - and that everything else (pricing writer, ambient request_id,
validation, fail-open) is the same.
"""

import inspect
import logging

import pytest

import usage.recording as usage_recording
from usage.recording import record_run_token_consumption, record_token_consumption
from utils.logging_config import reset_request_context, set_request_context


@pytest.fixture
def recorded(monkeypatch):
    """Capture writes and duration updates, with a stub user row."""
    calls = {"writes": [], "durations": []}

    def fake_log_token_usage(**kwargs):
        calls["writes"].append(kwargs)
        return 501

    def fake_update_usage_duration(log_id, duration_ms):
        calls["durations"].append((log_id, duration_ms))
        return True

    monkeypatch.setattr(usage_recording, "log_token_usage", fake_log_token_usage)
    monkeypatch.setattr(usage_recording, "update_usage_duration", fake_update_usage_duration)
    monkeypatch.setattr(
        usage_recording,
        "get_user_by_id",
        lambda user_id: {"id": user_id, "username": "user@example.com"},
    )
    monkeypatch.setattr(
        usage_recording,
        "get_user_by_username",
        lambda username: {"id": 42, "username": username, "client": "dino"},
    )
    return calls


@pytest.fixture
def run_context():
    """The run's id bound as the ambient request id, as the orchestrator does."""
    context = set_request_context(request_id="20261202_101500_b3_abcdef")
    yield
    reset_request_context(context)


def _valid(**overrides):
    kwargs = {
        "user_id": 42,
        "provider": "test-provider",
        "model": "analyst-model",
        "service": "/start-analysis",
        "token_input": 1200,
        "token_output": 300,
        "duration_ms": 95000,
    }
    kwargs.update(overrides)
    return kwargs


# --- public contract shape -------------------------------------------------


def test_signature_is_the_primary_writer_s_plus_the_duration():
    run_parameters = inspect.signature(record_run_token_consumption).parameters
    primary_parameters = inspect.signature(record_token_consumption).parameters

    assert set(run_parameters) == set(primary_parameters) | {"duration_ms"}
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in run_parameters.values())


def test_supplying_request_id_is_a_type_error(recorded):
    with pytest.raises(TypeError):
        record_run_token_consumption(**_valid(), request_id="deadbeef")


# --- outside a request -----------------------------------------------------


def test_records_outside_any_request(recorded, run_context):
    assert record_run_token_consumption(**_valid()) is True

    assert len(recorded["writes"]) == 1
    write = recorded["writes"][0]
    assert write["user_id"] == 42
    assert write["model"] == "analyst-model"
    assert write["service"] == "/start-analysis"
    assert write["token_input"] == 1200
    assert write["token_output"] == 300


def test_the_run_id_is_the_request_id(recorded, run_context):
    record_run_token_consumption(**_valid())

    assert recorded["writes"][0]["request_id"] == "20261202_101500_b3_abcdef"


def test_source_comes_from_the_user_row(recorded, run_context):
    record_run_token_consumption(**_valid())

    assert recorded["writes"][0]["source"] == "dino"


def test_the_run_duration_is_written_on_the_new_row(recorded, run_context):
    record_run_token_consumption(**_valid(duration_ms=95000))

    assert recorded["durations"] == [(501, 95000)]


def test_zero_consumption_and_duration_are_accepted(recorded, run_context):
    assert record_run_token_consumption(**_valid(token_input=0, token_output=0, duration_ms=0)) is True


# --- validation ------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"duration_ms": -1},
        {"duration_ms": 1.5},
        {"duration_ms": True},
        {"duration_ms": None},
        {"token_input": -1},
        {"service": " "},
    ],
)
def test_invalid_fields_raise(recorded, overrides):
    with pytest.raises(ValueError):
        record_run_token_consumption(**_valid(**overrides))

    assert recorded["writes"] == []


# --- failure model ---------------------------------------------------------


def _boom(*args, **kwargs):
    raise RuntimeError("database unreachable")


def test_write_failure_returns_false_and_writes_no_duration(recorded, run_context, monkeypatch):
    monkeypatch.setattr(usage_recording, "log_token_usage", _boom)

    assert record_run_token_consumption(**_valid()) is False
    assert recorded["durations"] == []


def test_duration_failure_returns_false_without_raising(recorded, run_context, monkeypatch):
    monkeypatch.setattr(usage_recording, "update_usage_duration", _boom)

    assert record_run_token_consumption(**_valid()) is False


def test_unknown_user_returns_false(recorded, run_context, monkeypatch):
    monkeypatch.setattr(usage_recording, "get_user_by_id", lambda user_id: None)

    assert record_run_token_consumption(**_valid()) is False
    assert recorded["writes"] == []


def test_failure_emits_the_shared_safe_diagnostic(recorded, run_context, monkeypatch, caplog):
    monkeypatch.setattr(usage_recording, "log_token_usage", _boom)

    with caplog.at_level(logging.WARNING, logger="usage.recording"):
        record_run_token_consumption(**_valid())

    messages = [r.getMessage() for r in caplog.records if r.name == "usage.recording"]
    assert len(messages) == 1
    assert "event=usage_token_recording_failed" in messages[0]
    assert "database unreachable" not in messages[0]
