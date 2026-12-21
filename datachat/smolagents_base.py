"""
smolagents_base.py
------------------

What a smolagents-backed engine needs, whatever it is for.

An engine here is a CodeAgent on a LiteLLM model that may read the read-only
SQL datasource through the guarded sql_engine tool, and that guards its final
answer with a contract the model is told about when it breaks it. This base
owns that plumbing:

- model construction from a provider/model pair;
- the single SQL gate: datasource resolved once, schema rendered into the
  instructions, sql_engine handed the identifiers from that same snapshot;
- agent construction with final_answer_checks (and the fallback for a
  smolagents that does not support them);
- one agent run on a fresh memory, with failure capture.

The analysis interviewer is built on it. DataChat still carries its own copy of
this plumbing in SmolagentsEngine.

Subclasses decide the rest through hooks: where their config comes from
(_init_config), what their instructions are (_build_instructions), which tools
they add besides sql_engine (_extra_tools), what a valid final answer is
(_check_final_answer) and how a turn is shaped (chat).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from smolagents import CodeAgent, LiteLLMModel
from smolagents.local_python_executor import PythonExecutor

import datachat.sql_datasource as sql_datasource
from datachat.sql_datasource import SqlDatasource
from datachat.sql_prompt import build_sql_addendum
from datachat.tools.sql_engine_tool import SqlEngineTool
from llm.cached_usage import sum_cache_tokens
from llm.litellm_factory import build_litellm_model, code_agent_options

logger = logging.getLogger(__name__)


@dataclass
class SmolagentsEngineBase:
    api_key: str
    user_name: str

    _agent: Optional[CodeAgent] = field(default=None, init=False, repr=False)
    _model: Optional[LiteLLMModel] = field(default=None, init=False, repr=False)

    _provider: str = field(default="", init=False, repr=False)
    _configured_model: str = field(default="", init=False, repr=False)
    _max_steps: int = field(default=12, init=False, repr=False)
    # Sent as reasoning_effort on every model call; None sends none (provider default).
    _reasoning_effort: Optional[str] = field(default=None, init=False, repr=False)
    _instructions: str = field(default="", init=False, repr=False)

    _final_answer_checks_supported: bool = field(default=False, init=False, repr=False)

    # The SQL datasource is resolved exactly once, in __post_init__, and passed
    # down to _build_instructions() and _sql_tools(). `None` means the
    # datasource is disabled or unconfigured, and is the single gate for
    # everything SQL: no reflection, no schema in the prompt, no sql_engine tool.
    _sql_datasource: Optional[SqlDatasource] = field(default=None, init=False, repr=False)
    _sql_ready: bool = field(default=False, init=False, repr=False)

    # Real relation -> real columns, from the very snapshot rendered into the
    # prompt. Derived there rather than fetched by the tool so that a TTL expiry
    # mid-session can never have the tool quoting names the agent was not shown.
    _sql_identifiers: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._init_paths()
        self._init_config()

        if not self._configured_model:
            self._set_missing_config()
            return

        self._model = self._build_model()
        if self._model is None:
            self._set_missing_config()
            return

        # Single gate: everything SQL hangs off this one resolution.
        self._sql_datasource = sql_datasource.get_datasource()

        self._instructions = self._build_instructions(self._sql_datasource)
        if not self._requirements_met():
            self._set_missing_config()
            return

        self._agent = self._build_agent(self._model, self._instructions)

    # --- hooks ---

    def _init_paths(self) -> None:
        """Per-session filesystem setup; none by default."""

    def _init_config(self) -> None:
        """Set _provider, _configured_model and _max_steps, and _reasoning_effort if any."""
        raise NotImplementedError

    def _build_instructions(self, datasource: Optional[SqlDatasource] = None) -> str:
        """The agent's system instructions, SQL addendum included when ready."""
        raise NotImplementedError

    def _extra_tools(self) -> list[Any]:
        """Tools the engine adds besides sql_engine; they come first."""
        return []

    def _requirements_met(self) -> bool:
        """Whether the engine can run once its instructions are built."""
        return True

    def _check_final_answer(self, *args: Any, **kwargs: Any) -> bool:
        raise NotImplementedError

    def _executor(self) -> Optional[PythonExecutor]:
        """The executor the agent's code runs in; smolagents' default when None."""
        return None

    def _model_options(self) -> dict[str, Any]:
        """Extra build_litellm_model() options (timeout, num_retries); none by default."""
        return {}

    # --- init helpers ---

    def _set_missing_config(self) -> None:
        self._model = None
        self._agent = None

    def _build_model(self) -> Optional[LiteLLMModel]:
        try:
            return build_litellm_model(
                provider=self._provider,
                configured_model=self._configured_model,
                temperature=0.0,
                reasoning_effort=self._reasoning_effort,
                **self._model_options(),
            )
        except Exception as e:
            # Callers only see a missing model; say why, without the traceback.
            logger.error(
                "event=litellm_model_build_failed engine=%s provider=%s model=%s detail=%s",
                type(self).__name__,
                self._provider,
                self._configured_model,
                e,
            )
            return None

    def _sql_addendum(
        self,
        datasource: Optional[SqlDatasource],
        load_template: Callable[[], str],
    ) -> Optional[str]:
        """
        The rendered SQL addendum, or None when SQL must stay out of the agent.

        Sets _sql_ready and _sql_identifiers on success, which is why
        instructions must be built before the tools.

        :param load_template: resolves the addendum prompt; only called when
            there is a datasource, so a disabled one costs no prompt lookup.
        """
        if datasource is None:
            return None

        result = build_sql_addendum(datasource, template=load_template())
        if result is None:
            return None

        self._sql_ready = True
        self._sql_identifiers = result.identifiers
        return result.text

    def _sql_tools(self, datasource: Optional[SqlDatasource] = None) -> list[Any]:
        """
        SQL tools, or an empty list when the datasource is disabled or its
        schema could not be reflected.

        Discovery is not a tool: the schema is reflected once and rendered into
        the instructions by _build_instructions(), so sql_engine is all the
        agent needs.
        """
        if datasource is None or not self._sql_ready:
            return []
        return [SqlEngineTool(datasource, identifiers=self._sql_identifiers)]

    def _build_agent(self, model: LiteLLMModel, instructions: str) -> Optional[CodeAgent]:
        tools = []
        tools.extend(self._extra_tools())
        tools.extend(self._sql_tools(self._sql_datasource))

        base_kwargs: dict[str, Any] = {
            "tools": tools,
            "model": model,
            "instructions": instructions,
            "max_steps": self._max_steps,
            "additional_authorized_imports": ["json"],
            **code_agent_options(model),
        }
        executor = self._executor()
        if executor is not None:
            base_kwargs["executor"] = executor

        try:
            agent = CodeAgent(**{**base_kwargs, "final_answer_checks": [self._check_final_answer]})
            self._final_answer_checks_supported = True
            return agent
        except TypeError:
            self._final_answer_checks_supported = False
            return CodeAgent(**base_kwargs)

    # --- run ---

    def _run_agent(self, task: str) -> tuple[Any, Optional[str]]:
        """
        One agent run on a fresh memory.

        Memory is reset on every run: whatever the agent must know across turns
        is put into the task or the instructions by the subclass.

        :return: (run_result, None) on success, (None, error message) on failure.
        """
        assert self._agent is not None
        try:
            run_result = self._agent.run(str(task), reset=True, return_full_result=True)
            return run_result, None
        except Exception as e:
            return None, str(e)

    def _token_usage(self, run_result: Any) -> dict[str, int]:
        """
        Tokens of the last run, as {"input", "output", "cache_read",
        "cache_write"}; {} when unknown.

        A finished run reports them on its result. A run that raised (an
        interrupted or failed one) has no result, but it did call the model:
        smolagents' monitor, reset at each run and updated at every step,
        still holds what it consumed until then, and the agent's memory still
        holds the steps.

        The cache counts are the part of "input" read from and written to the
        provider's prompt cache, summed over the same steps (llm.cached_usage).
        """
        if run_result is not None:
            usage = getattr(run_result, "token_usage", None)
            steps = getattr(run_result, "steps", None)
        else:
            try:
                usage = self._agent.monitor.get_total_token_counts() if self._agent is not None else None
            except Exception:
                usage = None
            steps = getattr(getattr(self._agent, "memory", None), "steps", None)

        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if not all(isinstance(n, int) and not isinstance(n, bool) for n in (input_tokens, output_tokens)):
            return {}
        cache_read, cache_write = sum_cache_tokens(steps or ())
        return {
            "input": input_tokens,
            "output": output_tokens,
            "cache_read": cache_read,
            "cache_write": cache_write,
        }

    def close(self) -> None:
        """Release per-session resources; none by default."""
