"""Prompt-cache token accounting: from a LiteLLM response to a priced Usage row.

Covers the model subclass (llm.litellm_factory.CachedUsageLiteLLMModel), the
count helpers (llm.cached_usage), the run serializer and engine token counts,
the cost formula, the 'logs'/'costs' persistence, the schema commands and the
admin cost form. No provider is called: LiteLLM's client is faked.
"""

import os
from types import SimpleNamespace

import litellm
import pytest
from flask import Flask
from smolagents import CodeAgent
from smolagents.models import ChatMessage, MessageRole
from smolagents.monitoring import TokenUsage

from datachat.smolagents_base import SmolagentsEngineBase
from infrastructure import database_methods as dm
from infrastructure import database_pg
from infrastructure.database_pg import SchemaChangeResult, compute_token_cost
from llm.cached_usage import CachedTokenUsage, cache_token_counts, sum_cache_tokens
from llm.litellm_factory import CachedUsageLiteLLMModel, build_litellm_model
from routes import admin as admin_route
from utils.agent_serialization import serialize_runresult

TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "templates")


def _response(content="Thought: done\n<code>\nfinal_answer('ok')\n</code>", **details):
    usage = litellm.Usage(prompt_tokens=100, completion_tokens=5, prompt_tokens_details=details or None)
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": content}}], usage=usage
    )


def _model(response):
    model = build_litellm_model(provider="Anthropic", configured_model="claude-x", api_key="k")
    model.client = SimpleNamespace(completion=lambda **kwargs: response)
    return model


def _user_message():
    return [ChatMessage(role=MessageRole.USER, content=[{"type": "text", "text": "hi"}])]


# --- reading LiteLLM usage --------------------------------------------------


def test_counts_come_from_litellms_normalized_prompt_token_details():
    usage = _response(cached_tokens=80, cache_creation_tokens=10).usage

    assert cache_token_counts(usage) == (80, 10)


def test_anthropic_top_level_fields_are_the_fallback():
    usage = {"prompt_tokens": 100, "cache_read_input_tokens": 60, "cache_creation_input_tokens": 7}

    assert cache_token_counts(usage) == (60, 7)


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"prompt_tokens_details": None}, {"prompt_tokens_details": {"cached_tokens": None}}],
)
def test_missing_counts_are_zero(usage):
    assert cache_token_counts(usage) == (0, 0)


@pytest.mark.parametrize("junk", [-5, True, "12", 3.5])
def test_junk_counts_are_zero(junk):
    assert cache_token_counts({"prompt_tokens_details": {"cached_tokens": junk}}) == (0, 0)


# --- the model subclass -----------------------------------------------------


def test_the_factory_builds_the_cache_counting_model():
    assert isinstance(_model(_response()), CachedUsageLiteLLMModel)


def test_a_reply_carries_the_cache_counts_and_unchanged_totals():
    message = _model(_response(cached_tokens=80, cache_creation_tokens=10)).generate(_user_message())

    assert message.token_usage == CachedTokenUsage(
        input_tokens=100, output_tokens=5, cache_read_tokens=80, cache_write_tokens=10
    )
    assert message.token_usage.total_tokens == 105


def test_a_reply_without_cache_details_counts_zero():
    message = _model(_response()).generate(_user_message())

    assert (message.token_usage.cache_read_tokens, message.token_usage.cache_write_tokens) == (0, 0)


# --- an agent run -----------------------------------------------------------


def test_an_agent_run_reports_its_cache_counts_through_the_serializer():
    agent = CodeAgent(tools=[], model=_model(_response(cached_tokens=80, cache_creation_tokens=10)))

    result = agent.run("x", return_full_result=True)

    assert serialize_runresult(result)["metrics"]["token_usage"] == {
        "input": 100,
        "output": 5,
        "total": 105,
        "cache_read": 80,
        "cache_write": 10,
    }


def test_a_run_without_token_counts_serializes_no_cache_counts():
    result = SimpleNamespace(steps=[], timing=None, token_usage=None, output="", state="success")

    usage = serialize_runresult(result)["metrics"]["token_usage"]

    assert usage["cache_read"] is None and usage["cache_write"] is None


def test_steps_are_summed_from_memory_objects_and_serialized_dicts():
    steps = [
        SimpleNamespace(token_usage=CachedTokenUsage(10, 1, cache_read_tokens=4, cache_write_tokens=2)),
        SimpleNamespace(token_usage=TokenUsage(10, 1)),
        SimpleNamespace(token_usage=None),
        {"token_usage": {"input_tokens": 9, "output_tokens": 1, "cache_read_tokens": 3, "cache_write_tokens": 0}},
        {"token_usage": None},
        {},
    ]

    assert sum_cache_tokens(steps) == (7, 2)


def _engine_with_agent(agent):
    engine = SmolagentsEngineBase.__new__(SmolagentsEngineBase)
    engine._agent = agent
    return engine


def test_engine_token_usage_includes_cache_counts_of_a_finished_run():
    agent = CodeAgent(tools=[], model=_model(_response(cached_tokens=80, cache_creation_tokens=10)))
    result = agent.run("x", return_full_result=True)

    assert _engine_with_agent(agent)._token_usage(result) == {
        "input": 100,
        "output": 5,
        "cache_read": 80,
        "cache_write": 10,
    }


def test_engine_token_usage_of_an_interrupted_run_reads_the_agents_memory():
    agent = CodeAgent(tools=[], model=_model(_response(cached_tokens=80, cache_creation_tokens=10)))
    agent.run("x", return_full_result=True)

    assert _engine_with_agent(agent)._token_usage(None) == {
        "input": 100,
        "output": 5,
        "cache_read": 80,
        "cache_write": 10,
    }


# --- pricing ----------------------------------------------------------------


def _cost(**overrides):
    values = dict(
        token_input=1000,
        token_output=100,
        token_input_cache_read=600,
        token_input_cache_write=200,
        token_input_cost=1.0,
        token_output_cost=5.0,
        token_input_cache_read_cost=0.1,
        token_input_cache_write_cost=1.25,
    )
    values.update(overrides)
    return compute_token_cost(**values)


def test_each_part_of_the_input_is_priced_at_its_own_cost():
    # 200 uncached x 1 + 600 read x 0.1 + 200 written x 1.25 + 100 out x 5
    assert _cost() == pytest.approx(200 + 60 + 250 + 500)


def test_without_cache_prices_the_cost_is_unchanged():
    assert _cost(token_input_cache_read_cost=None, token_input_cache_write_cost=None) == pytest.approx(
        1000 * 1.0 + 100 * 5.0
    )


def test_without_cache_counts_the_cost_is_unchanged():
    assert _cost(token_input_cache_read=0, token_input_cache_write=0) == pytest.approx(1000 + 500)


def test_a_free_cache_read_price_of_zero_is_used_not_ignored():
    assert _cost(token_input_cache_read_cost=0.0, token_input_cache_write=0) == pytest.approx(400 + 500)


def test_cache_counts_above_the_input_total_are_capped():
    # Everything read from the cache, nothing left to write or bill as uncached.
    assert _cost(token_input_cache_read=5000) == pytest.approx(1000 * 0.1 + 500)


# --- persistence ------------------------------------------------------------


class _Cursor:
    def __init__(self, cost_row):
        self._cost_row = cost_row
        self.executed = []

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def fetchone(self):
        return self._cost_row if len(self.executed) == 1 else (77,)


class _Connection:
    def __init__(self, cursor):
        self._cursor = cursor

    def cursor(self):
        return self._cursor

    def commit(self):
        pass

    def close(self):
        pass


def _log(cursor, monkeypatch, **cache):
    monkeypatch.setattr(database_pg, "connect", lambda: _Connection(cursor))
    return database_pg.log_token_usage(
        user_id=1,
        token_input=1000,
        token_output=100,
        model="claude-x",
        provider="Anthropic",
        service="/datachat",
        request_id="abc",
        source=None,
        **cache,
    )


def test_a_row_stores_the_counts_and_the_cache_aware_cost(monkeypatch):
    cursor = _Cursor(cost_row=(1.0, 5.0, 0.1, 1.25))

    assert _log(cursor, monkeypatch, token_input_cache_read=600, token_input_cache_write=200) == 77

    params = cursor.executed[1][1]
    assert params[4] == pytest.approx(200 + 60 + 250 + 500)
    assert params[-2:] == (600, 200)


def test_a_flow_that_cannot_observe_the_cache_stores_null(monkeypatch):
    cursor = _Cursor(cost_row=(1.0, 5.0, 0.1, 1.25))

    _log(cursor, monkeypatch)

    params = cursor.executed[1][1]
    assert params[4] == pytest.approx(1000 + 500)
    assert params[-2:] == (None, None)


def test_the_cost_lookup_selects_the_cache_prices():
    query, _params = dm.build_get_token_cost_query("p", "m", "2026-12-06")

    text = query.as_string(None)
    assert "token_input_cache_read_cost" in text and "token_input_cache_write_cost" in text


def test_the_insert_names_the_cache_columns():
    query, params = dm.build_insert_token_log_query(
        "2026-12-06 00:00:00", 1, 10, 5, 0.01, "m", "p", "/datachat", "abc", None,
        token_input_cache_read=4, token_input_cache_write=1,
    )

    text = query.as_string(None)
    assert '"token_input_cache_read"' in text and '"token_input_cache_write"' in text
    assert text.count("%s") == len(params)
    assert params[-2:] == (4, 1)


def test_the_cost_queries_carry_the_cache_prices():
    add_query, add_params = dm.build_add_cost_query("m", "p", 1.0, 5.0, "2026-01-01", "2026-12-31", 0.1, None)
    update_query, update_params = dm.build_update_cost_query(
        9, "m", "p", 1.0, 5.0, "2026-01-01", "2026-12-31", 0.1, None
    )

    assert add_query.as_string(None).count("%s") == len(add_params)
    assert add_params[-2:] == (0.1, None)
    assert update_query.as_string(None).count("%s") == len(update_params)
    assert update_params[-3:] == (0.1, None, 9)


def test_fresh_databases_get_the_cache_columns():
    import inspect

    source = inspect.getsource(database_pg.init_db)
    for column in (
        "token_input_cache_read INTEGER",
        "token_input_cache_write INTEGER",
        "token_input_cache_read_cost REAL",
        "token_input_cache_write_cost REAL",
    ):
        assert column in source


# --- schema commands --------------------------------------------------------


@pytest.mark.parametrize(
    "command, expected",
    [
        (
            "add_usage_cache_token_columns",
            [("logs", "token_input_cache_read", "INTEGER"), ("logs", "token_input_cache_write", "INTEGER")],
        ),
        (
            "add_cost_cache_price_columns",
            [("costs", "token_input_cache_read_cost", "REAL"), ("costs", "token_input_cache_write_cost", "REAL")],
        ),
    ],
)
def test_schema_commands_add_their_fixed_columns(monkeypatch, command, expected):
    calls = []

    def fake_add_column_if_missing(table_schema, table_name, column_name, column_type):
        calls.append((table_schema, table_name, column_name, column_type))
        return SchemaChangeResult.UNCHANGED

    monkeypatch.setattr(database_pg, "schema", "maui_schema")
    monkeypatch.setattr(database_pg, "add_column_if_missing", fake_add_column_if_missing)

    getattr(database_pg, command)()

    assert calls == [("maui_schema", *column) for column in expected]
    assert database_pg._resolve_cli_command(["database_pg.py", command]) is getattr(database_pg, command)
    assert database_pg._resolve_cli_command(["database_pg.py", command, "extra"]) is None


@pytest.mark.parametrize("command", ["add_usage_cache_token_columns", "add_cost_cache_price_columns"])
def test_a_failed_schema_change_raises(monkeypatch, command):
    monkeypatch.setattr(database_pg, "add_column_if_missing", lambda *a: SchemaChangeResult.FAILED)

    with pytest.raises(RuntimeError):
        getattr(database_pg, command)()


def test_real_is_an_allowed_column_type():
    assert "REAL" in database_pg._ALLOWED_COLUMN_TYPES


# --- admin cost form --------------------------------------------------------


def _client():
    app = Flask(__name__, template_folder=TEMPLATES_DIR)
    app.secret_key = "test-secret"
    app.register_blueprint(admin_route.admin_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["admin_logged_in"] = True
        sess["admin_username"] = "admin"
    return client


_COST_FORM = {
    "model": "claude-x",
    "provider": "Anthropic",
    "token_input_cost": "0.000001",
    "token_output_cost": "0.000005",
    "start_date_valid": "2026-01-01",
    "end_date_valid": "2026-12-31",
}


def test_adding_a_cost_stores_the_cache_prices(monkeypatch):
    calls = []
    monkeypatch.setattr(admin_route, "add_cost", lambda *a, **k: calls.append((a, k)))

    _client().post(
        "/admin/costs/add",
        data={**_COST_FORM, "token_input_cache_read_cost": "0.0000001", "token_input_cache_write_cost": ""},
    )

    assert calls[0][1] == {"token_input_cache_read_cost": 0.0000001, "token_input_cache_write_cost": None}


def test_editing_a_cost_stores_the_cache_prices(monkeypatch):
    calls = []
    monkeypatch.setattr(admin_route, "update_cost", lambda *a, **k: calls.append((a, k)))

    _client().post("/admin/costs/edit/9", data={**_COST_FORM, "token_input_cache_write_cost": "0.00000125"})

    assert calls[0][0][0] == 9
    assert calls[0][1] == {"token_input_cache_read_cost": None, "token_input_cache_write_cost": 0.00000125}


@pytest.mark.parametrize("bad", ["abc", "-1", "nan", "inf"])
def test_an_invalid_cache_price_is_refused(monkeypatch, bad):
    calls = []
    monkeypatch.setattr(admin_route, "add_cost", lambda *a, **k: calls.append((a, k)))

    response = _client().post("/admin/costs/add", data={**_COST_FORM, "token_input_cache_read_cost": bad})

    assert response.status_code == 302
    assert calls == []


def test_the_costs_page_shows_the_cache_prices(monkeypatch):
    monkeypatch.setattr(
        admin_route,
        "get_all_costs",
        lambda: [
            {
                "id": 1,
                "model": "claude-x",
                "provider": "Anthropic",
                "token_input_cost": 1e-06,
                "token_output_cost": 5e-06,
                "start_date_valid": "2026-01-01",
                "end_date_valid": "2026-12-31",
                "token_input_cache_read_cost": 1e-07,
                "token_input_cache_write_cost": None,
            }
        ],
    )

    page = _client().get("/admin/costs").get_data(as_text=True)

    assert "Cache Read Cost" in page and "1e-07" in page
    assert 'name="token_input_cache_write_cost"' in page
