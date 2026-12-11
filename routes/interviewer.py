"""
Analysis interviewer endpoints.

A session interviews the user about the analysis they want, grounded in the
SQL datasource, and ends with a brief the user approves:

- POST /start-analysis-interview  opens the session and returns the welcome,
                                  which asks the fixed goal question
- POST /analysis-interview        one step of the interview, by "action":
    answer   (default) answers the open questions; the first one states the goal
    approve  stores the pending draft and closes the session
    revise   keeps working on the pending draft: Q->A goes on
    decline  drops the pending draft and closes the session, storing nothing
- POST /end-analysis-interview    closes the session at any point
- GET  /analysis-briefs           the user's stored briefs, newest first, without
                                  their content (optionally of one status)
- GET  /analysis-brief            one stored brief of the user, by brief_id, with
                                  its content, prompt text and transcript

Only an approved brief is stored (analysis_briefs, status 'ready'); drafts live
in the session. Approval hands the stored brief's id to the data analyst, which
starts analysing it in the background (routes.analyst follows the run). A user
only ever sees their own briefs.
"""

import logging
import time
from typing import Any, Callable, Optional

from flask import Blueprint, Response, jsonify, request, current_app

from infrastructure.agent_manager import getInterviewer, createInterviewer, deleteInterviewer
from infrastructure.database_pg import edit_tokens, get_user_by_username, get_user_tokens
from datachat.sql_datasource import get_datasource as get_sql_datasource
from interviewer.engine_factory import create_interviewer_engine
from services.analysis_brief_service import get_brief, list_briefs, save_approved_brief
from analyst.service import start_analysis_payload
from routes.utils import assert_valid_api_key, iso_timestamps
from usage.recording import record_token_consumption
from utils.agent_logging import log_runresult
from utils.agent_serialization import serialize_runresult
from utils.logging_config import get_request_id

interviewer_bp = Blueprint("interviewer", __name__)

logger = logging.getLogger(__name__)

# The Usage service literal of an interview turn.
_USAGE_SERVICE = "/analysis-interview"

# Engine error codes that are the caller's fault or the server's, rather than
# an interview turn that went wrong and can simply be retried.
_ERROR_HTTP_STATUS = {"NO_PENDING_DRAFT": 400, "DRAFT_PENDING": 400, "MISSING_CONFIG": 500}

_ACTIONS = ("answer", "approve", "revise", "decline")

# The statuses of a stored brief (the analysis_briefs CHECK constraint).
_BRIEF_STATUSES = ("ready", "consumed", "archived")
_MAX_LISTED_BRIEFS = 200


def _read_headers() -> tuple[Optional[str], Optional[str], Optional[str]]:
    api_key = request.headers.get("X-API-KEY")
    user_email = request.headers.get("X-USER-EMAIL")
    user_name_header = request.headers.get("X-USER-NAME")
    user_name = (
        user_name_header.replace(" ", "_").strip() if user_name_header is not None else None
    )
    return api_key, user_email, user_name


def _missing_header_response(api_key, user_email) -> Optional[tuple[Response, int]]:
    if not api_key:
        return jsonify({"error": "Missing X-API-KEY header"}), 400
    if not user_email:
        return jsonify({"error": "Missing X-USER-EMAIL header"}), 400
    return None


def _not_enough_tokens_response(user_email: str, cost: int) -> Optional[tuple[Response, int]]:
    user_tokens = get_user_tokens(user_email)
    if user_tokens is None:
        return jsonify({"error": "Could not retrieve user tokens"}), 500
    if int(cost) > user_tokens:
        return jsonify({"error": "Not enough tokens", "user_tokens": user_tokens}), 500
    return None


def _to_response(result: dict[str, Any]) -> dict[str, Any]:
    """Engine result -> {"type", "value"} for the client."""
    kind = result.get("kind")
    if kind == "question":
        value = {"text": result["text"], "topic": result["topic"]}
    elif kind in ("brief_draft", "brief"):
        value = {
            "summary": result["summary"],
            "brief": result["brief"],
            "prompt_text": result["prompt_text"],
        }
    else:
        kind = "error"
        value = {"message": result.get("message", ""), "code": result.get("code")}
    return {"type": kind, "value": value}


def _error_code_of(response: Response) -> Optional[str]:
    """The error code a route response carries, at the top level or in an engine error."""
    body = response.get_json(silent=True)
    if not isinstance(body, dict):
        return None
    if body.get("code"):
        return str(body["code"])
    turn = body.get("response")
    if isinstance(turn, dict) and turn.get("type") == "error":
        return str((turn.get("value") or {}).get("code") or "ENGINE_ERROR")
    if "error" in body:
        return "REQUEST_ERROR"
    return None


def _log_request_end(
    runtime_logger: logging.Logger,
    request_id: str,
    request_started: float,
    http_status: int,
    user_email: Optional[str],
    action: Optional[str],
    error_code: Optional[str],
) -> None:
    runtime_logger.info(
        "interviewer_request_end request_id=%s status=%s http_status=%s duration_ms_total=%.2f user=%s action=%s error_code=%s",
        request_id,
        "error" if error_code else "ok",
        http_status,
        (time.time() - request_started) * 1000,
        user_email or "none",
        action or "none",
        error_code or "none",
    )


def _record_usage(engine, user_email: str, trace_payload: dict[str, Any]) -> bool:
    """
    Record the turn's provider consumption as a Usage row.

    Accounting is not a prerequisite of the turn: a failed user lookup skips
    recording and leaves the response and the token debit untouched. Only the
    exception type is named, never the username or the message.
    """
    try:
        user = get_user_by_username(user_email)
    except Exception as exc:
        logger.warning(
            "event=interviewer_usage_user_lookup_failed error_type=%s", type(exc).__name__
        )
        return False

    user_id = user.get("id") if user else None
    if not isinstance(user_id, int):
        return False

    # Absent token counts are serialized as None; a zero pair is a real
    # observation and is recorded as one.
    token_metrics = (trace_payload.get("metrics") or {}).get("token_usage") or {}
    return record_token_consumption(
        user_id=user_id,
        provider=engine.provider,
        model=engine.model,
        service=_USAGE_SERVICE,
        token_input=token_metrics.get("input") or 0,
        token_output=token_metrics.get("output") or 0,
        token_input_cache_read=token_metrics.get("cache_read"),
        token_input_cache_write=token_metrics.get("cache_write"),
    )


def _record_turn_run(
    engine,
    user_email: str,
    action: str,
    answer: str,
    result: dict[str, Any],
    runtime_logger: logging.Logger,
    request_id: str,
) -> None:
    """
    Audit-log and account the turn's agent run, whatever the turn's outcome.

    A run whose result is an error has still consumed provider tokens, so it
    is recorded too; a turn that ran no model (or whose run raised) leaves no
    trace and records nothing.
    """
    response_kind = result.get("kind") or "unknown"

    trace = None
    try:
        trace = engine.get_last_trace()
    except Exception as exc:
        logger.warning("event=interviewer_trace_read_failed error_type=%s", type(exc).__name__)

    trace_payload: Optional[dict[str, Any]] = None
    if isinstance(trace, dict) and trace.get("run_result") is not None:
        try:
            trace_payload = serialize_runresult(trace["run_result"])
            if isinstance(trace_payload.get("metrics"), dict):
                trace_payload["metrics"]["duration_ms"] = trace.get("duration_ms")
        except Exception as exc:
            logger.error(
                "event=interviewer_trace_serialize_failed error_type=%s", type(exc).__name__
            )

    structured_log_ok = False
    db_log_ok = False
    if trace_payload is not None:
        try:
            log_runresult(
                trace["run_result"],
                user=user_email,
                namespace="interviewer",
                language="N/A",
                question=answer,
                extra={
                    "channel": "interviewer",
                    "action": action,
                    "response_kind": response_kind,
                },
            )
            structured_log_ok = True
        except Exception as exc:
            logger.error(
                "event=interviewer_structured_log_failed error_type=%s", type(exc).__name__
            )

        db_log_ok = _record_usage(engine, user_email, trace_payload)

    runtime_logger.info(
        "interviewer_trace_status request_id=%s user=%s action=%s trace_present=%s structured_log_ok=%s db_log_ok=%s",
        request_id,
        user_email,
        action,
        trace_payload is not None,
        structured_log_ok,
        db_log_ok,
    )


def _run_turn(
    engine,
    user_email: str,
    action: str,
    answer: str,
    turn: Callable[[], dict[str, Any]],
    runtime_logger: logging.Logger,
    request_id: str,
) -> tuple[Response, int]:
    """
    Run one interview turn; tokens are spent only on a usable turn, while the
    provider consumption of any agent run is recorded.

    :param turn: callable running the turn on the engine and returning its result.
    """
    config = current_app.config["MAUI_CONFIG"]

    engine_started = time.time()
    result = turn()
    runtime_logger.info(
        "interviewer_engine_done request_id=%s user=%s action=%s duration_ms=%.2f response_kind=%s",
        request_id,
        user_email,
        action,
        (time.time() - engine_started) * 1000,
        result.get("kind") or "unknown",
    )

    _record_turn_run(engine, user_email, action, answer, result, runtime_logger, request_id)

    payload: dict[str, Any] = {"response": _to_response(result)}

    if result.get("kind") == "error":
        return jsonify(payload), _ERROR_HTTP_STATUS.get(result.get("code"), 200)

    # Spends User's tokens
    edit_tokens(user_email, -int(config.interviewer_token_cost))
    return jsonify(payload), 200


@interviewer_bp.route("/start-analysis-interview", methods=["POST"])
def startAnalysisInterview() -> Response | tuple[Response, int]:
    config = current_app.config["MAUI_CONFIG"]

    api_key, user_email, user_name = _read_headers()
    missing = _missing_header_response(api_key, user_email)
    if missing is not None:
        return missing

    assert_valid_api_key(api_key, user_email)

    if not user_name:
        return jsonify({"error": "Missing X-USER-NAME header"}), 400

    body = request.get_json(silent=True) or request.form
    lang = body.get("lang") or "ENG"

    # The interview is about database data: without the datasource there is
    # nothing to explore and no schema to ground the brief in.
    if get_sql_datasource() is None:
        return (
            jsonify(
                {
                    "error": "SQL datasource unavailable",
                    "detail": "the analysis interviewer requires the SQL datasource (DATACHAT_SQL_ENABLED)",
                }
            ),
            400,
        )

    # Starting is free (no model call), but pointless without the tokens for
    # the first turn.
    not_enough = _not_enough_tokens_response(user_email, config.interviewer_token_cost)
    if not_enough is not None:
        return not_enough

    try:
        engine = createInterviewer(
            api_key,
            lambda: create_interviewer_engine(
                api_key=str(api_key),
                user_name=user_name,
                config=config.interviewer,
                lang=lang,
            ),
        )
    except Exception as e:
        return jsonify({"error": f"Failed to create Interviewer: {str(e)}"}), 500

    if not engine.is_ready:
        deleteInterviewer(api_key, user_name)
        return jsonify({"error": "Interviewer not configured", "code": "MISSING_CONFIG"}), 500

    # The welcome ends with the fixed goal question: the user's first
    # /analysis-interview answer replies to it.
    agent_response: dict[str, Any] = {
        "Agent active": "active",
        "welcome": engine.bootstrap(lang).suggested_questions_html,
    }
    return jsonify(agent_response)


@interviewer_bp.route("/analysis-interview", methods=["POST"])
def analysisInterview() -> Response | tuple[Response, int]:
    config = current_app.config["MAUI_CONFIG"]
    _logger = current_app.config["DATACHAT_RUNTIME_LOGGER"]

    request_id = get_request_id()
    request_started = time.time()

    def end(
        response: Response,
        status: int,
        action: Optional[str],
        error_code: Optional[str] = None,
    ) -> tuple[Response, int]:
        _log_request_end(
            _logger, request_id, request_started, status, user_email, action,
            error_code or _error_code_of(response),
        )
        return response, status

    api_key, user_email, user_name = _read_headers()
    missing = _missing_header_response(api_key, user_email)
    if missing is not None:
        return end(
            *missing, None, "MISSING_API_KEY" if not api_key else "MISSING_USER_EMAIL"
        )

    assert_valid_api_key(api_key, user_email)

    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return end(jsonify({"error": "Missing JSON body"}), 400, None, "MISSING_JSON_BODY")

    answer = str(body.get("answer") or "").strip()
    action = body.get("action") or "answer"
    if action not in _ACTIONS:
        return end(
            jsonify({"error": "action must be one of " + ", ".join(_ACTIONS)}),
            400,
            None,
            "INVALID_ACTION",
        )
    if action == "answer" and not answer:
        return end(jsonify({"error": "Missing answer string"}), 400, action, "MISSING_ANSWER")

    engine = getInterviewer(api_key)

    _logger.info(
        "interviewer_request_start request_id=%s user=%s action=%s engine=%s answer_len=%s",
        request_id,
        user_email,
        action,
        engine.__class__.__name__ if engine is not None else "none",
        len(answer),
    )

    if not engine:
        return end(
            jsonify({"error": "Interviewer not active for this Api Key"}),
            400,
            action,
            "INTERVIEWER_NOT_ACTIVE",
        )

    if action in ("approve", "decline"):
        response, status = (
            _approve(engine, str(api_key), user_email) if action == "approve" else _decline(engine)
        )
        if status == 200:
            # The interview is over. X-USER-NAME is not required here, and
            # deleteInterviewer only checks that some user is named.
            deleteInterviewer(api_key, user_name or user_email)
    else:
        not_enough = _not_enough_tokens_response(user_email, config.interviewer_token_cost)
        if not_enough is not None:
            not_enough_code = (
                "NOT_ENOUGH_TOKENS"
                if "user_tokens" in (not_enough[0].get_json(silent=True) or {})
                else "USER_TOKENS_NOT_FOUND"
            )
            return end(*not_enough, action, not_enough_code)
        response, status = _run_turn(
            engine,
            user_email,
            action,
            answer,
            (lambda: engine.reject(answer or None))
            if action == "revise"
            else (lambda: engine.chat(answer)),
            _logger,
            request_id,
        )

    return end(response, status, action)


def _no_pending_draft_response(verb: str) -> tuple[Response, int]:
    return (
        jsonify({"error": f"There is no brief draft to {verb}", "code": "NO_PENDING_DRAFT"}),
        400,
    )


def _approve(engine, api_key: str, user_email: str) -> tuple[Response, int]:
    """
    Store the pending draft, mark it approved, and start the data analyst on it.

    Stored first: should the database refuse it, the draft is still pending
    and the user can simply approve again. No model call, no tokens spent by
    the interviewer; the analysis spends its own (ANALYST_TOKEN_COST). Should
    it not start (no tokens, a run already going), the approval still stands:
    the response says why under "analysis", and the stored brief (status
    'ready') can be run later with /start-analysis.
    """
    draft = engine.pending_draft
    if draft is None:
        return _no_pending_draft_response("approve")

    try:
        saved = save_approved_brief(
            user_email=user_email,
            brief=draft["brief"],
            prompt_text=draft["prompt_text"],
            transcript=engine.transcript,
            model=engine.model,
            provider=engine.provider,
        )
    except RuntimeError:
        return jsonify({"error": "Failed to save the analysis brief"}), 500

    result = engine.approve()
    analysis, _ = start_analysis_payload(
        api_key=api_key,
        user_email=user_email,
        brief_id=saved["brief_id"],
        config=current_app.config["MAUI_CONFIG"],
    )
    return (
        jsonify({"response": _to_response(result), "brief_id": saved["brief_id"], "analysis": analysis}),
        200,
    )


def _decline(engine) -> tuple[Response, int]:
    """Drop the pending draft: nothing is stored. No model call, no tokens spent."""
    if engine.pending_draft is None:
        return _no_pending_draft_response("decline")

    return jsonify({"response": {"type": "declined", "value": {}}}), 200


@interviewer_bp.route("/end-analysis-interview", methods=["POST"])
def endAnalysisInterview() -> Response | tuple[Response, int]:
    api_key, user_email, user_name = _read_headers()
    missing = _missing_header_response(api_key, user_email)
    if missing is not None:
        return missing

    assert_valid_api_key(api_key, user_email)

    if not user_name:
        return jsonify({"error": "Missing X-USER-NAME header"}), 400

    deleted_engine = deleteInterviewer(api_key, user_name)
    if deleted_engine is not None:
        return jsonify({"Agent deleted succesfully": "active"})
    else:
        return jsonify({"Agent was not active for this key": api_key})


@interviewer_bp.route("/analysis-briefs", methods=["GET"])
def analysisBriefs() -> Response | tuple[Response, int]:
    api_key, user_email, _ = _read_headers()
    missing = _missing_header_response(api_key, user_email)
    if missing is not None:
        return missing

    assert_valid_api_key(api_key, user_email)

    status = request.args.get("status") or None
    if status is not None and status not in _BRIEF_STATUSES:
        return jsonify({"error": "status must be one of " + ", ".join(_BRIEF_STATUSES)}), 400
    try:
        limit = min(max(int(request.args.get("limit", 50)), 1), _MAX_LISTED_BRIEFS)
    except ValueError:
        return jsonify({"error": "limit must be an integer"}), 400

    try:
        briefs = list_briefs(user_email=str(user_email), status=status, limit=limit)
    except RuntimeError:
        return jsonify({"error": "Could not list the briefs", "code": "BRIEFS_UNAVAILABLE"}), 500
    return jsonify({"briefs": briefs}), 200


@interviewer_bp.route("/analysis-brief", methods=["GET"])
def analysisBrief() -> Response | tuple[Response, int]:
    api_key, user_email, _ = _read_headers()
    missing = _missing_header_response(api_key, user_email)
    if missing is not None:
        return missing

    assert_valid_api_key(api_key, user_email)

    brief_id = request.args.get("brief_id", type=int)
    if brief_id is None:
        return jsonify({"error": "brief_id must be an integer"}), 400

    try:
        brief = get_brief(brief_id, str(user_email))
    except RuntimeError:
        return jsonify({"error": "Could not load the brief", "code": "BRIEF_UNAVAILABLE"}), 500
    # Another user's brief is not found, rather than forbidden: its id says nothing.
    if brief is None:
        return jsonify({"error": "Brief not found", "code": "BRIEF_NOT_FOUND"}), 404

    return jsonify({"brief": iso_timestamps(brief)}), 200
