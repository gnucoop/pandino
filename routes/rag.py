import logging
import os
from typing import Union, Optional

from flask import Blueprint, Response, current_app, jsonify, request
from werkzeug.exceptions import HTTPException

import infrastructure.database_pg as database_pg
from infrastructure.database_pg import (
    edit_tokens,
    get_user_by_username,
)
from utils.operational_event import build_operational_event
from usage.attribution import attribute_usage_to_user
from usage.recording import record_token_consumption
from usage.request_state import get_usage_log_id
from infrastructure.ai import choose_emb_model
from infrastructure.vector_store import MauiVectorStore
from services.completion_service import complete_chat, CompletionRequest
from services.agentchat_service import run_agentchat
from config import PROVIDER_API_KEY_MAP
from routes.utils import assert_valid_api_key

rag_bp = Blueprint("rag", __name__)

logger = logging.getLogger(__name__)


@rag_bp.route("/completion.json", methods=["POST"])
def completion_handler() -> Union[Response, tuple[Response, int]]:
    try:
        r = request.get_json()
        if not r:
            return jsonify({"error": "No JSON data provided"}), 400

        required_keys = ["chat", "username"]
        missing_keys = [key for key in required_keys if key not in r]
        if missing_keys:
            return (
                jsonify({"error": f"Missing required keys: {', '.join(missing_keys)}"}),
                400,
            )

        api_key = request.headers.get("X-API-KEY")
        if not api_key:
            return jsonify({"error": "Missing X-API-KEY header"}), 400

        assert_valid_api_key(api_key, r["username"])

        attribute_usage_to_user(username=r["username"])

        config = current_app.config["MAUI_CONFIG"]

        # Token check
        user_tokens = database_pg.get_user_tokens(r["username"])
        if user_tokens is None:
            return jsonify({"error": "Could not retrieve user tokens"}), 500

        token_cost = int(config.completion_token_cost or "1")
        if token_cost > user_tokens:
            return (
                jsonify({"error": "Not enough tokens", "user_tokens": user_tokens}),
                500,
            )

        # Request assembly
        chat_request = CompletionRequest(
            username=r["username"],
            info=r.get("info", []),
            chat=r["chat"],
        )
        namespace = r.get("namespace") or config.rag.default_namespace

        # Scelta modelli
        llm_type = config.models.completion_model_provider or "google"
        model = config.models.completion_model or "gemini-2.5-flash"
        provider_api_key = os.getenv(PROVIDER_API_KEY_MAP.get(llm_type, ""))
        emb_llm_type = config.models.completion_embedding_model_provider or "Deepinfra"
        emb_model = (
            config.models.completion_embedding_model
            or "intfloat/multilingual-e5-large-instruct"
        )
        emb_api_key = os.getenv(PROVIDER_API_KEY_MAP.get(emb_llm_type, ""))

        embeddings = choose_emb_model(emb_llm_type, emb_model, api_key=emb_api_key)

        store = MauiVectorStore(embeddings, namespace)
        language = r.get("language", "ENG")
        resp = complete_chat(
            chat_request,
            store,
            llm_type,
            model,
            language,
            api_key=provider_api_key,
            top_k=config.rag.top_k,
            min_sim=config.rag.min_sim,
        )

        if resp["answer"] or resp["vectors"]:
            edit_tokens(r["username"], -token_cost)

            log_id = None

            user = get_user_by_username(r["username"])
            if user:
                user_id = user.get("id")
                token_in = resp["token_usage"]["input_tokens"]
                token_out = resp["token_usage"]["output_tokens"]
                if isinstance(user_id, int) and (token_in > 0 or token_out > 0):

                    if record_token_consumption(
                        user_id=user_id,
                        provider=llm_type,
                        model=model,
                        service="/completion.json",
                        token_input=token_in,
                        token_output=token_out,
                    ):
                        # Preserve the existing response contract without exposing row identity
                        # through the recording API.
                        log_id = get_usage_log_id()

            if resp["vectors"]:
                for vec in resp["vectors"]:
                    vec["similarity"] += 0.3

            response_payload = {
                "answer": resp["answer"],
                "vectors": resp["vectors"],
            }

            if log_id is not None:
                response_payload["log_id"] = log_id

            return jsonify(response_payload), 200

        return jsonify({"error": "No response from chat completion"}), 500

    except Exception as exc:
        # Persist only the exception type at the terminal failure boundary.
        message, extra = build_operational_event(
            event="completion_uncontrolled_failure",
            error_type=type(exc).__name__,
        )
        logger.error(message, extra=extra)
        return jsonify({"error": "An unexpected error occurred"}), 500


@rag_bp.route("/agentchat", methods=["POST"])
def agentchat() -> Response | tuple[Response, int]:
    """
    AI endpoint based on Smolagents.
    The agent must always use DinoRetrieverTool to retrieve context
    before generating the response.
    """
    try:

        # === INPUT VALIDATION ===

        r = request.get_json()
        if not r:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "no_json"},
            )
            logger.warning(message, extra=extra)
            return jsonify({"error": "No JSON data provided"}), 400

        required = ["chat", "username"]
        missing = [k for k in required if k not in r]
        if missing:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "missing_required_keys"},
            )
            logger.warning(message, extra=extra)
            return (
                jsonify({"error": f"Missing required keys: {', '.join(missing)}"}),
                400,
            )

        api_key = request.headers.get("X-API-KEY")
        if not api_key:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "missing_api_key"},
            )
            logger.warning(message, extra=extra)
            return jsonify({"error": "Missing X-API-KEY header"}), 400

        # === Validate the provided API key for the given user email ===

        assert_valid_api_key(api_key, r["username"])

        attribute_usage_to_user(username=r["username"])

        config = current_app.config["MAUI_CONFIG"]

        # === PARAMETERS WITH FALLBACK ===

        chat = r["chat"]
        if not isinstance(chat, list) or not chat:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "invalid_chat"},
            )
            logger.warning(message, extra=extra)
            return jsonify({"error": "Invalid 'chat': expected non-empty list"}), 400

        namespace = r.get("namespace") or config.rag.default_namespace
        language = r.get("language") or "ITA"
        token_cost = config.completion_token_cost

        logger.info(
            "event=agentchat_request_started namespace=%s language=%s",
            namespace,
            language,
        )

        # === TOKEN CHECK ===
        user_tokens = database_pg.get_user_tokens(r["username"])
        if user_tokens is None:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "token_balance_unavailable"},
            )
            logger.warning(message, extra=extra)
            return jsonify({"error": "Could not retrieve user tokens"}), 500
        if token_cost > user_tokens:
            message, extra = build_operational_event(
                event="agentchat_request_rejected",
                details={"reason": "insufficient_tokens"},
            )
            logger.warning(message, extra=extra)
            return (
                jsonify({"error": "Not enough tokens", "user_tokens": user_tokens}),
                403,
            )

        result = run_agentchat(
            chat=chat,
            namespace=namespace,
            language=language,
            username=r["username"],
            config=config,
        )
        payload = result["payload"]
        model_clean = result["model"]
        provider = result["provider"]
        duration_ms = payload.get("metrics", {}).get("duration_ms", 0)

        log_id: Optional[int] = None

        # === DATABASE TOKEN USAGE LOGGING ===

        # The accounting-side user lookup is not a prerequisite of the agent
        # response: a failure here skips recording and leaves the response
        # untouched.
        try:
            user = get_user_by_username(r["username"])
        except Exception as exc:
            logger.warning(
                "event=agentchat_usage_user_lookup_failed error_type=%s",
                type(exc).__name__,
            )
            user = None

        if user:
            user_id = user.get("id")

            # The serialized runtime reports absent token counts as None.
            token_metrics = payload.get("metrics", {}).get("token_usage", {})
            token_input = token_metrics.get("input") or 0
            token_output = token_metrics.get("output") or 0

            if isinstance(user_id, int) and record_token_consumption(
                user_id=user_id,
                provider=provider,
                model=model_clean,
                service="/agentchat",
                token_input=token_input,
                token_output=token_output,
                token_input_cache_read=token_metrics.get("cache_read"),
                token_input_cache_write=token_metrics.get("cache_write"),
            ):
                # Preserve the existing response contract without exposing row identity
                # through the recording API.
                log_id = get_usage_log_id()

        # === TOKEN MANAGEMENT ===

        answer_text = payload.get("answer", "")
        if answer_text:
            edit_tokens(r["username"], -token_cost)

        logger.info(
            "event=agentchat_request_completed duration_ms=%s "
            "tools=%s vectors=%s follow_ups=%s",
            duration_ms,
            len(payload.get("tool_calls", [])),
            len(payload.get("vectors", [])),
            len(payload.get("follow_ups", [])),
        )

        if log_id is not None:
            payload["log_id"] = log_id

        return jsonify(payload), 200

    except HTTPException:
        # Flask/Werkzeug HTTP errors raised inside this route (abort(403) from
        # assert_valid_api_key, BadRequest/UnsupportedMediaType from
        # request.get_json()) are already fully classified responses. Let them
        # propagate to Flask's default handling instead of being reclassified
        # as uncontrolled failures.
        raise

    except RuntimeError as e:
        # Persist only the classification this boundary actually knows. The
        # exception class here is always RuntimeError, so error_type would
        # carry no diagnostic value. Not exception-aware: the legacy line
        # carried no traceback, and the obligation is to preserve runtime
        # depth, not to add it.
        message, extra = build_operational_event(
            event="agentchat_uncontrolled_failure",
            details={"reason": "service_error"},
        )
        logger.error(message, extra=extra)
        return jsonify({"error": str(e)}), 500

    except Exception as e:
        # Exception-aware, because the two legacy lines this replaces did put
        # a full traceback on stderr. The traceback stays on the runtime
        # stream; the persisted row carries the exception class only.
        message, extra = build_operational_event(
            event="agentchat_uncontrolled_failure",
            details={"reason": "unhandled"},
            error_type=type(e).__name__,
        )
        logger.exception(message, extra=extra)
        return jsonify({"error": "An unexpected error occurred"}), 500
