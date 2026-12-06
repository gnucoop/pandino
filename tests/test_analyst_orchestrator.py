"""
Tests for the analyst orchestrator: brief loading, planning and its fallback,
task order, retries, skipped dependents, the chart phase, the report phase and
its fallback, cancellation, metadata and progress events.

Engines are scripted fakes: the planner returns a plan (by default the one the
code fallback derives), each task engine runs a function of the task id that
saves outputs and returns a result, the chart engine saves a chart: exactly
what real agents would leave behind.
"""

import json

import pytest

import analyst.orchestrator as orchestrator
import datachat.schema_snapshot_loader as loader
from analyst.orchestrator import Orchestrator
from analyst.plan import plan_from_brief
from analyst.run import AnalysisRun
from tests.analyst_helpers import COLUMNS, make_config, valid_brief
from tests.fake_sql_datasource import FakeDatasource
from utils.logging_config import get_request_id

DONE = {"kind": "task_done", "summary": "ok"}

# What the orchestrator stored per run_id (analysis_report_service.save_report),
# and every save in order: reset for each test by the environment fixture.
SAVED: dict = {}
SAVES: list = []


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    loader.invalidate_snapshot()
    SAVED.clear()
    SAVES.clear()

    def save_report(**row):
        SAVED[row["run_id"]] = row
        SAVES.append(row)

    monkeypatch.setattr(orchestrator, "save_report", save_report)
    env = {"brief": valid_brief(), "consumed": []}
    monkeypatch.setattr(
        orchestrator, "get_brief",
        lambda brief_id, user_email=None: {"brief": env["brief"]} if env["brief"] else None,
    )
    monkeypatch.setattr(
        orchestrator.sql_datasource, "get_datasource",
        lambda: FakeDatasource(tables=["orders"], columns=COLUMNS),
    )
    monkeypatch.setattr(orchestrator, "mark_brief_consumed", lambda brief_id: env["consumed"].append(brief_id))

    # Usage accounting: the user row and every recorded row, with the ambient
    # request id at the time of recording.
    env.update(user={"id": 9}, usage=[], usage_ok=True)
    monkeypatch.setattr(orchestrator, "get_user_by_username", lambda email: env["user"])

    def record_run_token_consumption(**row):
        env["usage"].append({**row, "request_id": get_request_id()})
        return env["usage_ok"]

    monkeypatch.setattr(orchestrator, "record_run_token_consumption", record_run_token_consumption)
    yield env
    loader.invalidate_snapshot()


def make_run():
    return AnalysisRun(run_id="r1", brief_id=3, api_key="k", user_email="u@x")


OUTPUTS = {
    "data_preparation": {"row_count": 10},
    "by_country": {"total_revenue": 99.5},
    "final_summary": {"key_findings": ["Italy leads"]},
}


def planner_engine(behaviour=None):
    """A PlannerAgentEngine stand-in; behaviour(brief) -> result, default the code plan."""

    class FakePlanner:
        def __init__(self, *, brief, **kwargs):
            self.brief = brief
            self.token_usage = {"input": 30, "output": 3}

        def run(self):
            if behaviour is not None:
                return behaviour(self.brief)
            return {"kind": "plan", "plan": plan_from_brief(self.brief, {"orders": ()})}

    return FakePlanner


def task_engine(behaviour):
    """A TaskAgentEngine stand-in; behaviour(task, attempt) -> result."""
    calls = []

    class FakeTaskEngine:
        def __init__(self, *, state, task, on_step, on_insight, **kwargs):
            self.state, self.task, self.on_step, self.on_insight = state, task, on_step, on_insight
            self.token_usage = {"input": 10, "output": 1}

        def run(self):
            calls.append(self.task.id)
            return behaviour(self.task, calls.count(self.task.id))

        def variables(self):
            return {}

    FakeTaskEngine.calls = calls
    return FakeTaskEngine


def succeed(task, attempt):
    task.outputs.update(OUTPUTS.get(task.id) or {key: 1 for key in task.required})
    return DONE


class SavingChartEngine:
    def __init__(self, *, state, **kwargs):
        self.state = state
        self.token_usage = {"input": 20, "output": 2}

    def run(self):
        self.state.charts["revenue"] = {
            "title": "Revenue", "task_id": "charts",
            "spec": {"type": "bar", "data": {"labels": ["IT"], "datasets": [{"data": [99.5]}]}},
        }
        return {"kind": "charts_done", "saved": 1, "skipped": []}


class FailingChartEngine:
    def __init__(self, **kwargs):
        self.token_usage = {}

    def run(self):
        return {"kind": "error", "message": "model down", "code": "RUN_FAILED"}


class SavingReportEngine:
    def __init__(self, *, state, **kwargs):
        self.state = state
        self.token_usage = {"input": 50, "output": 5}

    def run(self):
        self.state.html = "<html>report</html>"
        self.state.report_saved = True
        return {"kind": "report_saved"}


class FailingReportEngine:
    def __init__(self, **kwargs):
        self.token_usage = {}

    def run(self):
        return {"kind": "error", "message": "model down", "code": "RUN_FAILED"}


def execute(
    task_behaviour=succeed, report=SavingReportEngine, retries=1, run=None,
    planner=None, charts=SavingChartEngine, config=None,
):
    run = run or make_run()
    engine = task_engine(task_behaviour)
    config = config or make_config(task_retries=retries)
    Orchestrator(
        run, config,
        planner_engine=planner or planner_engine(),
        task_engine=engine,
        chart_engine=charts,
        report_engine=report,
    ).execute()
    return run, engine.calls


def events(run):
    return [e["type"] for e in run.progress.since(0)[0]]


def metadata():
    return SAVED["r1"]["metadata"]


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_a_run_executes_every_task_in_order_then_writes_the_report(environment):
    run, calls = execute()

    assert calls == ["data_preparation", "by_country", "final_summary"]
    assert run.status == "completed" and run.report_ready
    assert (run.tasks_done, run.tasks_total) == (3, 3)
    assert events(run) == [
        "run_started", "plan_started", "plan_ready",
        "task_started", "task_completed",
        "task_started", "task_completed",
        "task_started", "task_completed",
        "charts_started", "charts_saved",
        "report_started", "report_saved", "run_completed",
    ]
    assert environment["consumed"] == [3]

    meta = metadata()
    assert meta["status"] == "completed"
    assert meta["metrics"]["metrics"] == {"total_revenue": 99.5}
    assert meta["tokens"]["task:by_country"] == {"input": 10, "output": 1, "cache_read": 0, "cache_write": 0}
    assert meta["tokens"]["report"] == {"input": 50, "output": 5, "cache_read": 0, "cache_write": 0}
    assert meta["tokens"]["plan"] == {"input": 30, "output": 3, "cache_read": 0, "cache_write": 0}
    assert meta["tokens"]["charts"] == {"input": 20, "output": 2, "cache_read": 0, "cache_write": 0}
    assert meta["chart_agent"] == {"done": True, "error": None, "skipped": [], "step_errors": []}
    assert meta["report_agent"] == {"fallback": False, "error": None, "step_errors": []}

    row = SAVED["r1"]
    assert (row["brief_id"], row["user_email"], row["status"]) == (3, "u@x", "completed")
    assert row["html"] == "<html>report</html>"
    assert row["plan"]["title"] == "Revenue by country"
    assert row["state"]["tasks"]["by_country"]["outputs"] == {"total_revenue": 99.5}
    assert row["started_at"] and row["finished_at"]


def test_the_run_is_saved_as_it_progresses_and_gets_its_report_last():
    execute()

    # After planning, after each of the 3 tasks, after the charts, at the end.
    assert [save["status"] for save in SAVES] == ["running"] * 4 + ["charting", "completed"]
    assert all(save["html"] is None for save in SAVES[:-1])
    assert all(save["finished_at"] is None for save in SAVES[:-1])


# ---------------------------------------------------------------------------
# Failures and retries
# ---------------------------------------------------------------------------


def test_a_failed_attempt_is_retried():
    def flaky(task, attempt):
        if task.id == "by_country" and attempt == 1:
            return {"kind": "error", "message": "missing outputs", "code": "INVALID_OUTPUT"}
        return succeed(task, attempt)

    run, calls = execute(flaky)

    assert calls.count("by_country") == 2
    assert "task_retry" in events(run)
    assert run.status == "completed"


def test_a_failed_exploratory_task_is_not_retried():
    def planned(brief):
        plan = plan_from_brief(brief, {"orders": ()})
        plan["tasks"].insert(2, {"id": "explore", "name": "Explore", "mission": "Look around.",
                                 "depends_on": [], "outputs": ["oddities"], "exploratory": True})
        return {"kind": "plan", "plan": plan}

    def flaky(task, attempt):
        if attempt == 1 and task.id in ("by_country", "explore"):
            return {"kind": "error", "message": "missing outputs", "code": "INVALID_OUTPUT"}
        return succeed(task, attempt)

    run, calls = execute(flaky, retries=3, planner=planner_engine(planned))

    assert calls.count("explore") == 1
    assert calls.count("by_country") == 2
    assert metadata()["tasks"]["explore"] == "failed"
    assert run.status == "completed"


def test_a_retry_receives_what_the_failed_attempt_computed():
    seen = []

    def flaky(task, attempt):
        if task.id == "by_country":
            seen.append(dict(task.carried))
            if attempt == 1:
                return {"kind": "error", "message": "out of steps", "code": "INVALID_OUTPUT"}
        return succeed(task, attempt)

    engine = task_engine(flaky)
    engine.variables = lambda self: {"partial": 42}
    run = make_run()
    Orchestrator(
        run, make_config(task_retries=1),
        planner_engine=planner_engine(), task_engine=engine,
        chart_engine=SavingChartEngine, report_engine=SavingReportEngine,
    ).execute()

    assert seen == [{}, {"partial": 42}]
    assert metadata()["tasks"]["by_country"] == "completed"


def test_an_impossible_task_is_not_retried_and_its_dependents_are_skipped():
    def impossible(task, attempt):
        if task.id == "by_country":
            return {"kind": "error", "message": "No data.", "code": "AGENT_ERROR"}
        return succeed(task, attempt)

    run, calls = execute(impossible)

    assert calls == ["data_preparation", "by_country"]
    meta = metadata()
    assert meta["tasks"] == {"data_preparation": "completed", "by_country": "failed", "final_summary": "failed"}
    assert run.status == "completed"


def test_a_run_with_nothing_completed_fails_without_a_report(environment):
    def broken(task, attempt):
        return {"kind": "error", "message": "boom", "code": "RUN_FAILED"}

    run, calls = execute(broken, retries=0)

    assert run.status == "failed"
    assert "nothing to report" in run.error
    assert events(run)[-1] == "run_failed"
    assert environment["consumed"] == []


def test_a_missing_brief_fails_the_run(environment):
    environment["brief"] = None
    run, calls = execute()
    assert run.status == "failed" and "not found" in run.error
    assert calls == []


# ---------------------------------------------------------------------------
# Planning and charts
# ---------------------------------------------------------------------------


def test_the_planner_plan_drives_the_run():
    def planned(brief):
        plan = plan_from_brief(brief, {"orders": ()})
        plan["tasks"].insert(2, {"id": "explore", "name": "Explore", "mission": "Look around.",
                                 "depends_on": [], "outputs": ["oddities"], "exploratory": True})
        return {"kind": "plan", "plan": plan}

    run, calls = execute(planner=planner_engine(planned))

    assert calls == ["data_preparation", "by_country", "explore", "final_summary"]
    ready = [e for e in run.progress.since(0)[0] if e["type"] == "plan_ready"][0]
    assert ready["data"] == {"tasks": 4, "exploratory": 1, "charts": 1, "planner": True, "planner_error": None}
    assert metadata()["planner"] == {"used": True, "error": None, "step_errors": []}


def test_a_failed_planner_falls_back_to_the_code_plan():
    message = "The planner failed: litellm.Timeout: Request timed out"
    failing = planner_engine(lambda brief: {"kind": "error", "message": message, "code": "RUN_FAILED"})
    run, calls = execute(planner=failing)

    assert run.status == "completed"
    assert calls == ["data_preparation", "by_country", "final_summary"]
    ready = [e for e in run.progress.since(0)[0] if e["type"] == "plan_ready"][0]
    assert ready["data"]["planner"] is False
    # Why it failed is kept, not only that it did.
    assert ready["data"]["planner_error"] == message
    assert metadata()["planner"] == {"used": False, "error": message, "step_errors": []}


def test_the_errors_of_a_failed_task_steps_are_kept_in_the_state():
    def failing(task, attempt):
        if task.id == "data_preparation":
            for step in range(1, 5):
                task_step = _Step(step, "x = 1", error=RuntimeError(f"QUERY_TIMEOUT on step {step}\nselect ..."))
                failing.callbacks[task.id](task_step, agent=_Agent())
            return {"kind": "error", "message": "out of steps", "code": "INVALID_OUTPUT"}
        return succeed(task, attempt)

    engine = task_engine(failing)
    failing.callbacks = {}
    original_init = engine.__init__

    def capture(self, *, task, on_step, **kwargs):
        original_init(self, task=task, on_step=on_step, **kwargs)
        failing.callbacks[task.id] = on_step

    engine.__init__ = capture
    run = make_run()
    Orchestrator(
        run, make_config(task_retries=1),
        planner_engine=planner_engine(), task_engine=engine,
        chart_engine=SavingChartEngine, report_engine=SavingReportEngine,
    ).execute()

    errors = SAVED["r1"]["state"]["tasks"]["data_preparation"]["step_errors"]
    # Two attempts of four errors each: the last five are kept, first line only.
    assert len(errors) == 5
    assert errors[0] == "attempt 1, step 4: RuntimeError: QUERY_TIMEOUT on step 4"
    assert errors[-1] == "attempt 2, step 4: RuntimeError: QUERY_TIMEOUT on step 4"
    assert all("select" not in e for e in errors)


@pytest.mark.parametrize(
    "brief",
    [{"goal": "Why did margins fall?"}, {"fasi": [{"titolo": "Conta", "obiettivo": "Contare gli ordini"}]}, "just text"],
)
def test_a_brief_of_any_shape_gets_analysed(environment, brief):
    environment["brief"] = brief
    failing = planner_engine(lambda b: {"kind": "error", "message": "x", "code": "RUN_FAILED"})

    run, calls = execute(planner=failing)

    assert run.status == "completed", run.error
    assert calls


def test_a_missing_planner_configuration_fails_the_run():
    missing = planner_engine(lambda b: {"kind": "error", "message": "x", "code": "MISSING_CONFIG"})
    run, calls = execute(planner=missing)
    assert run.status == "failed" and "not configured" in run.error
    assert calls == []


def test_failed_charts_do_not_stop_the_report():
    run, _ = execute(charts=FailingChartEngine)

    assert run.status == "completed"
    assert "charts_failed" in events(run)
    assert metadata()["chart_agent"] == {
        "done": False, "error": "model down", "skipped": [], "step_errors": [],
    }


def test_the_reasons_for_skipped_charts_are_kept():
    class SkippingChartEngine(SavingChartEngine):
        def run(self):
            return {"kind": "charts_done", "saved": 0,
                    "skipped": [{"chart": "revenue", "reason": "no output holds revenue by country"}]}

    execute(charts=SkippingChartEngine)

    assert metadata()["chart_agent"]["skipped"] == [
        {"chart": "revenue", "reason": "no output holds revenue by country"}
    ]


def test_insights_are_reported_as_progress():
    class InsightTaskEngine(task_engine(succeed)):
        def run(self):
            if self.task.id == "by_country":
                self.on_insight("Italy is 80% of revenue.")
            return super().run()

    run = make_run()
    config = make_config()
    Orchestrator(run, config, planner_engine=planner_engine(), task_engine=InsightTaskEngine,
                 chart_engine=SavingChartEngine, report_engine=SavingReportEngine).execute()

    insight = [e for e in run.progress.since(0)[0] if e["type"] == "insight"][0]
    assert insight["message"] == "Italy is 80% of revenue." and insight["task_id"] == "by_country"


def test_a_failed_report_agent_falls_back_to_a_plain_report():
    run, _ = execute(report=FailingReportEngine)

    assert run.status == "completed"
    html = SAVED["r1"]["html"]
    assert "Revenue by country" in html and "<h2>By country</h2>" in html
    assert metadata()["report_agent"] == {"fallback": True, "error": "model down", "step_errors": []}


def test_an_internal_error_fails_the_run_cleanly():
    def crash(task, attempt):
        raise RuntimeError("bug")

    run, _ = execute(crash)
    assert run.status == "failed"
    assert run.error == "The analysis failed because of an internal error."
    assert metadata()["status"] == "failed"


# ---------------------------------------------------------------------------
# Cancellation and progress
# ---------------------------------------------------------------------------


def test_a_cancelled_run_stops_between_tasks(environment):
    run = make_run()

    def cancel_after_first(task, attempt):
        run.cancel()
        return succeed(task, attempt)

    run, calls = execute(cancel_after_first, run=run)

    assert calls == ["data_preparation"]
    assert run.status == "cancelled"
    assert events(run)[-1] == "run_cancelled"
    assert environment["consumed"] == []


# ---------------------------------------------------------------------------
# Usage accounting
# ---------------------------------------------------------------------------


def _usage_by_model(environment):
    return {row["model"]: (row["token_input"], row["token_output"]) for row in environment["usage"]}


def _task_model_tokens():
    """The tokens metadata counts on the task model: every label but plan and report."""
    tokens = [t for label, t in metadata()["tokens"].items() if label not in ("plan", "report")]
    return sum(t["input"] for t in tokens), sum(t["output"] for t in tokens)


def test_a_run_records_one_usage_row_per_model(environment):
    run, _ = execute()

    assert run.status == "completed"
    # Planner (30/3) and report (50/5) on the report model; tasks and charts on the task model.
    assert _usage_by_model(environment) == {
        "report/model": (80, 8),
        "task/model": _task_model_tokens(),
    }
    for row in environment["usage"]:
        assert row["user_id"] == 9
        assert row["provider"] == "Deepinfra"
        assert row["service"] == "/analysis-run"
        assert isinstance(row["duration_ms"], int) and row["duration_ms"] >= 0


def test_a_run_on_one_model_records_a_single_row(environment):
    config = make_config(report_provider="Deepinfra", report_model="task/model")

    execute(config=config)

    task_input, task_output = _task_model_tokens()
    assert _usage_by_model(environment) == {"task/model": (task_input + 80, task_output + 8)}


def test_a_task_named_like_an_agent_is_counted_on_the_task_model(environment):
    brief = environment["brief"]
    brief["sub_tasks"][2]["id"] = "report"

    run, calls = execute()

    assert run.status == "completed"
    assert calls == ["data_preparation", "by_country", "report"]
    assert metadata()["tokens"]["task:report"] == {"input": 10, "output": 1, "cache_read": 0, "cache_write": 0}
    assert metadata()["tokens"]["report"] == {"input": 50, "output": 5, "cache_read": 0, "cache_write": 0}
    # Planner and report agent on the report model; the three tasks and the charts on the task model.
    assert _usage_by_model(environment) == {"report/model": (80, 8), "task/model": (50, 5)}


def test_the_usage_rows_carry_the_run_id_as_request_id(environment):
    execute()

    assert {row["request_id"] for row in environment["usage"]} == {"r1"}
    # Bound for the run only.
    assert get_request_id() == "-"


def test_a_cancelled_run_records_its_usage_so_far(environment):
    run = make_run()

    def cancel_after_first(task, attempt):
        run.cancel()
        return succeed(task, attempt)

    execute(cancel_after_first, run=run)

    # The planner and the one task that ran; no charts, no report.
    assert _usage_by_model(environment) == {"report/model": (30, 3), "task/model": (10, 1)}


def test_a_failed_run_records_its_usage(environment):
    def crash(task, attempt):
        raise RuntimeError("bug")

    run, _ = execute(crash)

    assert run.status == "failed"
    # The crashing task engine reported nothing; the planner's tokens remain.
    assert _usage_by_model(environment) == {"report/model": (30, 3)}


def test_a_run_that_consumed_nothing_records_no_row(environment):
    environment["brief"] = None

    run, _ = execute()

    assert run.status == "failed"
    assert environment["usage"] == []


def test_an_accounting_failure_does_not_change_how_the_run_ends(environment):
    environment["usage_ok"] = False

    run, _ = execute()

    assert run.status == "completed"
    assert events(run)[-1] == "run_completed"


def test_a_failed_user_lookup_skips_recording_only(environment, monkeypatch):
    def broken_lookup(email):
        raise RuntimeError("db down")

    monkeypatch.setattr(orchestrator, "get_user_by_username", broken_lookup)

    run, _ = execute()

    assert run.status == "completed"
    assert environment["usage"] == []


def test_an_unknown_user_records_no_usage(environment):
    environment["user"] = None

    run, _ = execute()

    assert run.status == "completed"
    assert environment["usage"] == []


class _Step:
    def __init__(self, number, code, error=None):
        self.step_number, self.code_action, self.error = number, code, error


class _Agent:
    tools = {"load_dataset": None, "sql_stats": None, "final_answer": None}

    def __init__(self):
        self.interrupted = False

    def interrupt(self):
        self.interrupted = True


def test_the_step_callback_names_the_tools_called_and_never_the_code():
    run = make_run()
    callback = orchestrator.step_callback(run, "prep")

    callback(_Step(2, 'df = load_dataset(name="x", query="SELECT secret FROM t")\nfinal_answer({})'), agent=_Agent())

    event = run.progress.since(0)[0][0]
    assert event["type"] == "step" and event["task_id"] == "prep"
    assert event["data"] == {"step": 2, "tools": ["load_dataset"], "error": False}
    assert "secret" not in json.dumps(event)


def test_a_step_error_is_collected_but_stays_out_of_the_event():
    run = make_run()
    errors = []
    callback = orchestrator.step_callback(run, "prep", errors, prefix="attempt 1, ")

    callback(_Step(3, "x = 1", error=ValueError("column \"secret\" does not exist")), agent=_Agent())

    assert errors == ['attempt 1, step 3: ValueError: column "secret" does not exist']
    event = run.progress.since(0)[0][0]
    assert event["data"]["error"] is True
    assert "secret" not in json.dumps(event)


def test_the_step_callback_interrupts_a_cancelled_run():
    run = make_run()
    run.cancel()
    agent = _Agent()
    orchestrator.step_callback(run, None)(_Step(1, ""), agent=agent)
    assert agent.interrupted
    assert run.progress.since(0)[0] == []
