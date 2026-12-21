# Pandino — Developer Documentation

Comprehensive guide for developers who need to understand, extend, run, or deploy
the Pandino Flask application.

> **Pandino** is a multi-tenant LLM gateway / backend that exposes a unified HTTP API
> for: conversational data analysis (CSV → questions), Retrieval-Augmented Generation
> (RAG) over ingested documents, an agentic "AI tutor" endpoint, document comparison,
> audio transcription / audio-to-form, and an admin panel for prompt / user / cost /
> logging management.

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Project Structure](#2-project-structure)
3. [Prerequisites & Local Setup](#3-prerequisites--local-setup)
4. [Configuration System (`config.py`)](#4-configuration-system-configpy)
5. [Database Layer](#5-database-layer)
6. [Running the Application](#6-running-the-application)
7. [Layered Architecture In Depth](#7-layered-architecture-in-depth)
8. [HTTP API Reference](#8-http-api-reference)
9. [Authentication, Users & Tokens](#9-authentication-users--tokens)
10. [RAG / Vector Store](#10-rag--vector-store)
11. [DataChat Engine](#11-datachat-engine)
    - [11b. Analysis Interviewer](#11b-analysis-interviewer)
    - [11c. Data Analyst](#11c-data-analyst)
12. [Prompt Management (DB-driven)](#12-prompt-management-db-driven)
13. [Admin Panel](#13-admin-panel)
14. [Adding a New Endpoint (Step-by-Step)](#14-adding-a-new-endpoint-step-by-step)
15. [Testing](#15-testing)
16. [Deployment & CI/CD](#16-deployment--cicd)
17. [Conventions & Style](#17-conventions--style)

---

## 1. High-Level Architecture

Pandino is a **Flask 3** application built around a strict layered architecture:

```
                 ┌─────────────────────────────────────────────┐
   HTTP  ──────► │  routes/        Flask Blueprints (thin HTTP) │
                 └──────────────────────┬──────────────────────┘
                                        │  (validation, auth, token accounting)
                                        ▼
                 ┌─────────────────────────────────────────────┐
                 │  services/      Business / orchestration     │
                 └──────────────────────┬──────────────────────┘
                                        │  (pure logic, no Flask)
                                        ▼
                 ┌─────────────────────────────────────────────┐
                 │  infrastructure/  DB, vector store, AI, auth  │
                 │  datachat/        Data-analysis agent engine  │
                 │  llm/             LiteLLM model factory       │
                 │  utils/           Logging / serialization     │
                 └─────────────────────────────────────────────┘
```

**Core principles**

- **Routes are thin.** They validate headers, enforce auth + token budgets, delegate
  to a service, then log token usage. No business logic lives here.
- **Services are pure.** `services/*` contain orchestration with no Flask dependency,
  so they are unit-testable in isolation.
- **Infrastructure holds side-effects.** PostgreSQL access (`infrastructure/database_pg.py`),
  the PGVector store (`infrastructure/vector_store.py`), LLM/embedding factories
  (`infrastructure/ai.py`, `llm/litellm_factory.py`) and authentication gateways
  (`infrastructure/dino.py`, `infrastructure/external_auth.py`).
- **Configuration is centralized at the app boundary.** `config.load_config()`
  produces an immutable `AppConfig` dataclass that is attached to the Flask app
  (`app.config["MAUI_CONFIG"]`). A few infrastructure/admin paths keep explicit
  `os.environ` fallbacks for provider keys and runtime display.
- **Prompts are data.** Prompt templates live in code as defaults but can be
  overridden at runtime from the `prompts` DB table (see
  [§12](#12-prompt-management-db-driven)).

The application entry point is [`main.py`](main.py), which wires the 10 Blueprints,
initializes the DB and vector-store layers, configures logging, and starts the server.

---

## 2. Project Structure

```
pandino/
├── main.py                     # App entry point: creates Flask app, registers blueprints
├── config.py                   # AppConfig dataclasses + load_config() (single source of env reads)
├── requirements.txt            # Pinned dependencies
├── Dockerfile                  # Production image (gunicorn + gevent)
├── .env.example                # Template for environment variables
├── .python-version             # 3.10.13
│
├── routes/                     # HTTP layer (Flask Blueprints) — thin controllers
│   ├── system.py               #   /health, /, stub endpoints
│   ├── auth.py                 #   /checkpandinouser, /validateapikey
│   ├── users.py                #   /edittokens, /getusertokens, /feedback, /buyreport
│   ├── reporting.py            #   /prompt.txt
│   ├── documents.py            #   /compare_docs
│   ├── multimodal.py           #   /transcribe, /audioformcompilation
│   ├── ingestion.py            #   /storeragfile
│   ├── rag.py                  #   /completion.json, /agentchat
│   ├── datachat.py             #   /startdatachat, /datachat, /enddatachat
│   ├── interviewer.py          #   /start-analysis-interview, /analysis-interview, /end-analysis-interview, /analysis-briefs, /analysis-brief
│   ├── analyst.py              #   /start-analysis, /analysis-status, /analysis-reports, /analysis-report(-html), /end-analysis
│   ├── admin.py                #   /admin/* (web UI)
│   └── utils.py                #   assert_valid_api_key() shared helper
│
├── services/                   # Business logic (Flask-free, unit-testable)
│   ├── completion_service.py   #   RAG chat completion (LangChain)
│   ├── agentchat_service.py    #   Smolagents CodeAgent "Compass AI Tutor"
│   ├── rag_ingestion_service.py#   File → chunks → embeddings (PDF/TXT/MD/audio/image)
│   ├── prompt_service.py       #   Plain prompt → LLM reply (reporting)
│   ├── audio_form_service.py   #   Transcribed audio → JSON form filling
│   ├── retrieval_service.py    #   Centralized vector retrieval
│   ├── document_text_service.py#   Local extraction: PDF/DOCX/RTF/TXT → text
│   ├── document_extraction_service.py # Local extraction + OCR fallback orchestration
│   ├── document_ocr_service.py #   PDF page → PNG rendering (provider-independent)
│   ├── document_comparison_service.py # Multi-doc LLM comparison → JSON {score,summary,reasoning}
│   └── analysis_brief_service.py # Store / load user-approved analysis briefs
│
├── infrastructure/             # Side-effecting adapters
│   ├── database_pg.py          #   PostgreSQL access + Fernet-encrypted API keys
│   ├── database_methods.py     #   Parameterized SQL builders (psycopg.sql, injection-safe)
│   ├── vector_store.py         #   PGVector store wrapper (MauiVectorStore)
│   ├── ai.py                   #   choose_llm() / choose_emb_model() / vision / asr
│   ├── agent_manager.py        #   In-memory registry of active engines, per (agent kind, api key)
│   ├── retriever_tool.py       #   Smolagents Tool wrapping retrieval_service
│   ├── prompt_utils.py         #   load_prompt() / render_prompt() (DB → default → env)
│   ├── dino.py                 #   Dino GraphQL auth
│   ├── external_auth.py        #   Generic auth-gateway validation
│   └── file_manager.py         #   base64 / image-path helpers
│
├── datachat/                   # Conversational CSV analysis engine
│   ├── engine_interface.py     #   DataChatEngine Protocol + bootstrap result
│   ├── engine_factory.py       #   create_engine() dispatcher (currently "smolagents")
│   ├── smolagents_base.py      #   SmolagentsEngineBase: model, SQL gate, agent build, run (interviewer)
│   ├── smolagents_engine.py    #   Smolagents CodeAgent implementation
│   ├── final_answer_contract.py #  JSON final-answer contract helpers (SmolagentsEngineBase)
│   ├── sql_prompt.py           #   Schema snapshot → SQL addendum + identifier index (SmolagentsEngineBase)
│   ├── dataset_loader.py       #   CSV → pandas DataFrame
│   ├── bootstrap.py            #   LLM-driven bootstrap prompt builder
│   ├── bootstrap_static.py     #   Localized static HTML bootstrap (IT/EN/FR/ES)
│   ├── output_normalizer.py    #   Engine output → stable Dino response schema
│   ├── engine_output_adapter.py#   Coerce raw outputs into {kind,...} contract
│   ├── sql_guard.py            #   sqlglot validation of LLM-authored SQL
│   ├── sql_datasource.py       #   Read-only SQLAlchemy engine (optional datasource)
│   ├── schema_snapshot_loader.py #  Reflect the SQL schema once, cache, render for the prompt
│   └── tools/                  #   11 pandas-backed tools + 1 optional SQL tool
│       ├── aggregate_tool.py describe_tool.py missing_values_tool.py
│       ├── correlation_tool.py sample_rows_tool.py top_rows_tool.py
│       ├── filter_rows_tool.py row_count_tool.py plot_tool.py
│       ├── trend_tool.py unique_values_tool.py
│       ├── sql_engine_tool.py sql_tool_utils.py
│
├── interviewer/                # Analysis interviewer: interviews the user → analysis brief
│   ├── engine.py               #   InterviewerEngine(SmolagentsEngineBase): turns, guard, approval
│   ├── engine_factory.py       #   create_interviewer_engine()
│   ├── state.py                #   InterviewState: transcript, findings, drafts, interview rules
│   ├── brief.py                #   Brief schema: validate_brief(), render_brief_prompt()
│   ├── prompts.py              #   In-code prompt defaults (DB-overridable)
│   ├── bootstrap_static.py     #   Localized greeting (IT/EN/FR/ES)
│   └── tools/record_finding_tool.py # Keeps data findings across turns
│
├── analyst/                    # Data analyst: approved brief → HTML report
│   ├── README.md               #   Step-by-step guide to the module
│   ├── orchestrator.py         #   run_analysis(): brief → plan → tasks → charts → report
│   ├── plan.py                 #   The plan: validate_plan(), plan_from_brief() (any brief shape)
│   ├── planner_agent.py        #   PlannerAgentEngine: any brief → plan, adds exploration tasks
│   ├── task_agent.py           #   TaskAgentEngine(SmolagentsEngineBase): one task
│   ├── chart_agent.py          #   ChartAgentEngine: draws the planned charts from the outputs
│   ├── report_agent.py         #   ReportAgentEngine(SmolagentsEngineBase): writes the report
│   ├── run.py                  #   AnalysisRun: status, progress events, cancellation
│   ├── state.py                #   RunState: plan, outputs, insights, datasets, charts, tables
│   ├── service.py              #   start_analysis(), end_analysis() (Flask-free)
│   ├── sandbox.py              #   GuardedPythonExecutor: no file/network access from agent code
│   ├── sql_prompt.py           #   Schema addendum scoped to the plan's relations, large tables note
│   ├── metrics.py              #   metrics_config values, previous-run comparison
│   ├── model_options.py        #   Model call timeout and retries for the analyst engines
│   ├── report_template.py      #   HTML rendering (templates/report.html, Chart.js)
│   ├── values.py               #   numpy/pandas → JSON, bounded previews
│   ├── prompts.py              #   In-code prompt defaults (DB-overridable)
│   └── tools/                  #   20 tools: SQL, DataFrame analysis, saving, insights, report
│
├── llm/
│   └── litellm_factory.py      #   build_litellm_model() for Smolagents
│
├── utils/
│   ├── runtime_logging.py      #   datachat.runtime logger (stdout)
│   ├── agent_logging.py        #   Structured JSON logger → logs/agent_runs.log
│   └── agent_serialization.py  #   Smolagents RunResult → JSON payload
│
├── templates/admin/            # Jinja2 templates for the admin web UI
│   ├── base.html login.html dashboard.html users.html edit_user.html
│   ├── logs.html feedback.html prompts.html edit_prompt.html
│   ├── costs.html edit_cost.html rag_files.html
│   └── api_docs.html           #   Swagger UI page (renders project_docs/openapi.yaml)
│
├── project_docs/
│   ├── openapi.yaml            # Hand-maintained OpenAPI 3.0 spec (served in admin panel)
│   └── auth-flow.md            # Mermaid diagrams of the auth + endpoint-usage flow
│
├── docs/                       # Local ignored workspace for notes / Codex analyses
│
├── tests/                      # pytest suite
└── .github/workflows/          # CI: build_and_push.yml (multi-arch Docker)
```

---

## 3. Prerequisites & Local Setup

### Requirements

- **Python 3.10+** (`.python-version` pins `3.10.13`)
- **PostgreSQL 14+** with the **`pgvector`** extension enabled
- An **LLM provider account** with at least one API key (DeepInfra is the default;
  OpenAI, Anthropic, Google, Mistral, Groq, Deepseek, OpenRouter, Ollama are supported)
- A **Fernet-compatible `ENCRYPTION_KEY`** (used to encrypt API keys at rest)

### Step-by-step

```bash
# 1. Clone
git clone git@github.com:tulas75/pandino.git
cd pandino

# 2. Create a virtualenv (3.10+)
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate a Fernet key for ENCRYPTION_KEY
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

# 5. Generate the admin password hash (bcrypt)
python -c "import bcrypt; print(bcrypt.hashpw(b'my-strong-password', bcrypt.gensalt()).decode())"

# 6. Create the PostgreSQL database & enable pgvector
createdb pandino
psql pandino -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 7. Copy and fill in environment variables
cp .env.example .env
#   → fill in ENCRYPTION_KEY, PGUSER/PGPWD/PGHOST/PGDB, ADMIN_*,
#     ADMIN_PASSWORD_HASH, and at least one provider API key.

# 8. Initialize the relational schema (from the repository root)
python3 -m infrastructure.database_pg init_db
#   → must print "Database initialized successfully."; see §5.

# 9. Run the app (from the repository root, with the virtualenv activated)
make run-local          # → http://127.0.0.1:5000
```

> **Note:** the `load_dotenv()` call in `main.py` reads `.env` automatically, so
> exports are optional in development.

---

## 4. Configuration System (`config.py`)

Application configuration is loaded through `load_config()` (`config.py:156`).
Importing `config.py` has **no side effects**; the main `AppConfig` is created when
`load_config()` is called from `main.py`.

Known direct env reads still exist and are intentional:

- `infrastructure/ai.py` and `llm/litellm_factory.py` can fall back to provider
  API-key env vars when a caller does not pass an explicit key.
- `routes/admin.py` reads `.env` or `os.environ` for the dashboard environment view,
  filtered through explicit allowlists.
- DataChat internals read selected `DATACHAT_*` variables directly. The interviewer
  does not: it receives its `InterviewerConfig` from `AppConfig`.

### Required variables (no defaults — app refuses to start if missing)

| Variable                            | Purpose                                          |
| ----------------------------------- | ------------------------------------------------ |
| `ENCRYPTION_KEY`                    | Fernet key used to encrypt user API keys at rest |
| `PGUSER`, `PGPWD`, `PGHOST`, `PGDB` | PostgreSQL credentials                           |
| `ADMIN_USERNAME`                    | Admin panel login username                       |
| `ADMIN_PASSWORD_HASH`               | bcrypt hash of the admin password                |

### Optional variables (with defaults)

| Group               | Variables                                                                                                                | Default                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ |
| **DB**              | `PGPORT`, `MAUI_SCHEMA`                                                                                                  | `5432`, `public`                                       |
| **Models**          | `DATACHAT_MODEL/PROVIDER`, `PROMPT_*`, `COMPLETION_*`, `AUDIO_*`, `ASR_MODEL`, `VISION_*`, `COMPARE_DOCS_*`              | see `.env.example` (DeepInfra / Qwen / Gemma defaults) |
| **Compatible providers** | `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_API_KEY`, `ANTHROPIC_COMPATIBLE_BASE_URL`, `ANTHROPIC_COMPATIBLE_API_KEY`: the server behind the `OpenAICompatible` / `AnthropicCompatible` provider names. The base URL is required (no fallback to the vendor's API); the key is optional | empty: a missing base URL is logged at startup and raises when the model is built; a missing key sends a placeholder |
| **Anthropic limits** | `ANTHROPIC_MAX_TOKENS`, for `Anthropic` and `AnthropicCompatible` on both the LangChain and LiteLLM paths; an invalid value is logged and ignored | empty: nothing sent, the limit LangChain or LiteLLM picks for the model |
| **Token costs**     | `DATACHAT_TOKEN_COST`, `COMPLETION_TOKEN_COST`, `PROMPT_TOKEN_COST`, `AUDIO_FORM_TOKEN_COST`, `COMPARE_DOCS_TOKEN_COST`  | `1`                                                    |
| **RAG**             | `RAG_TOP_K`, `RAG_MIN_SIM`, `RAG_DEFAULT_NAMESPACE`                                                                      | `3`, `0.5`, `Dino`                                     |
| **DataChat engine** | `DATACHAT_ENGINE`, `DATACHAT_MAX_STEPS`, `DATACHAT_RATE_LIMIT_PER_MIN`, `DATACHAT_SESSION_TTL_MIN`, `DATACHAT_LOG_LEVEL` | `smolagents`, `12`, `0`, `60`, `INFO`                  |
| **DataChat SQL**    | `DATACHAT_SQL_ENABLED`, `DATACHAT_DB_PORT/SCHEMA`, `DATACHAT_SQL_MAX_ROWS/MAX_COLUMNS/MAX_CELL_CHARS`, `DATACHAT_SQL_STATEMENT_TIMEOUT_MS`, `DATACHAT_SQL_INCLUDE_VIEWS` (also gates view reflection), `DATACHAT_SQL_ALLOWED_TABLES/DENIED_TABLES` (tables, views and matviews alike), `DATACHAT_SQL_SCHEMA_TTL_S/SCHEMA_MAX_CHARS/SCHEMA_INCLUDE_FKS`, `DATACHAT_SQL_SCHEMA_PROFILE_VALUES/PROFILE_SAMPLE_ROWS/PROFILE_MAX_VALUES/PROFILE_MAX_VALUE_CHARS`, `DATACHAT_SQL_QUOTE_IDENTIFIERS` | `false`, `5432`/`public`, `200`/`25`/`300`, `10000`, `true`, empty, `3600`/`40000`/`true`, `true`/`50`/`3`/`32`, `true` |
| **Interviewer**     | `INTERVIEWER_PROVIDER/MODEL`, `INTERVIEWER_MAX_STEPS`, `INTERVIEWER_MAX_TURNS`, `INTERVIEWER_MAX_NOTES`, `INTERVIEWER_MIN_QUESTIONS` (clamped 4–10), `INTERVIEWER_TOKEN_COST` | DataChat's provider/model, `15`, `12`, `30`, `4`, `1` |
| **Analyst**         | `ANALYST_PROVIDER/MODEL` (task and chart agents), `ANALYST_REPORT_PROVIDER/MODEL` (planner and report agents), `ANALYST_PLAN_MAX_STEPS`, `ANALYST_TASK_MAX_STEPS`, `ANALYST_CHART_MAX_STEPS`, `ANALYST_REPORT_MAX_STEPS`, `ANALYST_TASK_RETRIES` (0–3), `ANALYST_MAX_EXTRA_TASKS` (0–5), `ANALYST_MAX_INSIGHTS` (0–50), `ANALYST_SQL_MAX_ROWS`, `ANALYST_DATASET_MAX_ROWS`, `ANALYST_OUTPUT_MAX_CHARS`, `ANALYST_PREVIEW_MAX_CHARS`, `ANALYST_MAX_CHARTS`, `ANALYST_CHART_MAX_POINTS`, `ANALYST_TOKEN_COST` | DataChat's provider/model (planner/report: the analyst's), `12`, `20`, `15`, `12`, `1`, `2`, `12`, `50`, `100000`, `20000`, `1500`, `20`, `500`, `1` |
| **Reasoning effort** | `DATACHAT_REASONING_EFFORT`, `INTERVIEWER_REASONING_EFFORT`, `ANALYST_REASONING_EFFORT` (task and chart agents), `ANALYST_REPORT_REASONING_EFFORT` (planner and report agents): `none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`, sent as LiteLLM's `reasoning_effort`; not inherited; see "Reasoning effort" below | empty: nothing sent, the provider's default (DeepSeek V4.1 Flash on Mistral does not reason) |
| **Auth**            | `AUTH_GATEWAY_URL`, `STRIPE_SK_KEY`                                                                                      | `http://localhost:3000/validate`, `None`               |

`DATACHAT_DB_HOST`, `DATACHAT_DB_NAME`, `DATACHAT_DB_USER` and `DATACHAT_DB_PASSWORD`
have **no defaults and never fall back to the `PG*` application database**: they are
required — and the app refuses to start — when `DATACHAT_SQL_ENABLED` is truthy, and
ignored otherwise. See §11 "SQL datasource".

### Reasoning effort: what is checked, and what is not

The `*_REASONING_EFFORT` settings take one common set of values
(`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`). That set is Maui's own, the
union of what the providers use; an individual model or provider may accept only
part of it. Accepting a value here means the setting is well-formed, not that the
configured model supports it.

When an effort is set, `llm/litellm_factory.py` asks LiteLLM
(`get_supported_openai_params`) whether that provider and model take the
`reasoning_effort` **parameter** at all, and raises while the model is being built
when they do not — so a provider without it (DeepInfra, Groq) stops the agent at
start-up with the reason logged, instead of failing at every step. The check ends
there. It establishes parameter support according to LiteLLM's capability
information; it does not establish that each accepted value works. LiteLLM
validates some values separately while it builds the request (on Anthropic, for
instance, `xhigh` and `max` are checked against the model's own capability flags),
and the provider validates the rest. An effort that passes start-up can still be
refused on the first call.

LiteLLM also translates and normalises the value into provider semantics rather
than forwarding it verbatim: a pass-through for some providers, a thinking flag or
a thinking-token budget for others. Different efforts can therefore produce the
same request (an adaptive-thinking Anthropic model handles `low`, `medium` and
`high` alike), and the mapping belongs to the installed LiteLLM version, so a
dependency upgrade can change what an unchanged setting sends.

With `OpenAICompatible` and `AnthropicCompatible` the capability answer is inferred
from the routing prefix and the model identifier you configure, never from the
gateway itself. That identifier is whatever the gateway expects, so the answer need
not describe the model actually served: a name the `openai` prefix does not
recognise passes the check whether or not the gateway reasons at all, while a name
the `anthropic` prefix does not recognise is refused at start-up even when the
gateway would have accepted it.

Maui keeps no model-capability registry of its own and adds no validation beyond
the parameter check above: such a registry would go stale with every model release
and every dependency bump. These are developer-controlled deployment settings, not
public API input, so choosing efforts the deployed models and endpoints actually
support is the developer's responsibility. An unsupported configuration surfaces
either while the model is built or when a request is executed.

Leaving a `*_REASONING_EFFORT` empty keeps the existing behaviour: no
`reasoning_effort` parameter is added to the request, no capability check runs, and
the model reasons as its provider decides by default.

### How to read config inside a route/service

```python
from flask import current_app
config = current_app.config["MAUI_CONFIG"]
config.models.completion_model          # str
config.rag.top_k                        # int
config.datachat_token_cost              # int
```

The resulting `AppConfig` is a frozen dataclass composed of sub-configs:
`DatabaseConfig`, `AdminConfig`, `ModelConfig`, `ApiKeysConfig`, `RagConfig`,
`DatachatConfig`, `DatachatSqlConfig`, `InterviewerConfig`.

### Provider → env-var map

`config.PROVIDER_API_KEY_MAP` (`config.py:18`) maps a provider name (e.g.
`"Deepinfra"`) to the env var holding its key (e.g. `DEEPINFRA_API_KEY`). This is
used by both `infrastructure/ai.py` (LangChain clients) and
`llm/litellm_factory.py` (Smolagents `LiteLLMModel`).

### Secrets and local notes

- Keep real secrets in `.env` or your orchestrator secret store; `.env` is ignored.
- The admin dashboard may show safe config values, but known secrets are rendered
  only as `configured` / `not set`.
- `project_docs/` is the versioned home for maintained project documentation such as
  [`project_docs/openapi.yaml`](project_docs/openapi.yaml) and
  [`project_docs/auth-flow.md`](project_docs/auth-flow.md).
- `/docs` is ignored by `.gitignore` and should be treated as a local workspace for
  notes, investigations, and Codex analyses, not as the API documentation source.

---

## 5. Database Layer

### Relational schema

Created by `database_pg.init_db()` (`infrastructure/database_pg.py:107`):

| Table       | Purpose                                                                                         |
| ----------- | ----------------------------------------------------------------------------------------------- |
| `users`     | `id, username, api_key (encrypted), date_valid_until, tokens (≥0)`                              |
| `logs`      | Token accounting: `user_id, date, token_input, token_output, cost, model, provider`, plus the context columns added since (`service`, `request_id`, `duration_ms`, `source`, origins, prompt-cache counts). One row is one provider consumption, not one request |
| `costs`     | Time-bounded token pricing per model+provider (input, output and the optional prompt-cache prices) used to compute `logs.cost` |
| `prompts`   | `title, version, message` — DB-overridable prompt templates                                     |
| `feedback`  | User thumbs-up/down on answers, optionally linked to `logs.id`                                  |
| `rag_files` | Tracking of ingested documents (`file_id`, namespace, chunk_count, language)                    |
| `analysis_briefs` | User-approved analysis briefs from the interviewer: `user_email, name, brief (JSONB), prompt_text, transcript (JSONB), model, provider, status (ready/consumed/archived), approved_at` |
| `analysis_reports` | Data analyst runs, one row per `run_id` updated as the run progresses: `brief_id, user_email, title, status, metadata (JSONB: metrics, tokens, agents' errors), plan (JSONB), state (JSONB: task outputs, insights, step errors), html (the report), started_at, finished_at` |

> **Plus** one PGVector table **per namespace** (e.g. `dino`, `farm`) created
> lazily by `ensure_pgvector_namespace_ready()` (`infrastructure/vector_store.py:57`).

### API-key encryption

User API keys are encrypted with Fernet **before** storage and decrypted on read
(`database_pg.get_cipher_suite()`). The `ENCRYPTION_KEY` env var is normalized into
a URL-safe Fernet key at `init()` time. Never store or log plaintext keys.

### Query building

All SQL is built via `infrastructure/database_methods.py`, which returns
`(psycopg.sql.Composed, params)` tuples. Identifiers use `sql.Identifier` and
values use `%s` placeholders — **this is how SQL-injection safety is enforced**.
When adding a query, always add a `build_*_query()` helper here rather than
string-formatting SQL inside `database_pg.py`.

### Second datasource: `datachat/sql_datasource.py`

There are two independent database layers, and they never share a connection:

| | `infrastructure/database_pg.py` | `datachat/sql_datasource.py` |
| --- | --- | --- |
| Driver | psycopg 3 directly | SQLAlchemy 2.0 over psycopg 3 |
| Access | read-write | read-only, enforced at four layers |
| Database | the application DB (`PG*`) | a dedicated DB (`DATACHAT_DB_*`) |
| Reached by | routes and services | the DataChat agent, when enabled |

This is the first first-party use of `sqlalchemy.create_engine` in maui (SQLAlchemy
was previously only a transitive dependency of `langchain_postgres`). See §11
"SQL datasource" for the read-only guarantees.

### Database CLI

`database_pg.py` is also runnable as a CLI, for user management and for the
governed additive schema changes.

#### Supported invocation

Run it **as a module, from the repository root**:

```bash
python3 -m infrastructure.database_pg <command>
```

Use whichever interpreter the target instance is meant to run — the venv's
`python`, `python3`, or the container's interpreter; `python3` above is only a
placeholder for it. What matters is the **module form** and the **working
directory**.

`infrastructure/database_pg.py` imports top-level packages (`from config import
…`, `from infrastructure.database_methods import …`, `database_pg.py:15-16`).
Invoking it by file path puts `infrastructure/` on `sys.path` instead of the
repository root, so the import fails immediately with
`ModuleNotFoundError: No module named 'config'`. The module form is therefore the
only supported invocation.

#### Commands

Exactly these commands are accepted, per `_resolve_cli_command()`
(`database_pg.py:2448`) and `print_help()` (`database_pg.py:2424`):

| Command                                     | Arguments               | Purpose                                          |
| ------------------------------------------- | ----------------------- | ------------------------------------------------ |
| `init_db`                                   | –                       | Create any missing tables (see below)            |
| `add_user`                                  | `<username> <api_key>`  | Create a user                                    |
| `remove_user`                               | `<username>`            | Delete a user                                    |
| `get_user_by_username`                      | `<username>`            | Print one user                                   |
| `edit_tokens`                               | `<username> <quantity>` | Add/remove tokens                                |
| `list_users`                                | –                       | List all users                                   |
| `print_keys`                                | –                       | Print stored API keys                            |
| `add_usage_service_column`                  | –                       | Add `logs.service` if missing                    |
| `add_usage_request_id_column`               | –                       | Add `logs.request_id` if missing                 |
| `add_usage_duration_ms_column`              | –                       | Add `logs.duration_ms` if missing                |
| `add_user_client_column`                    | –                       | Add `users.client` if missing                    |
| `add_usage_source_column`                   | –                       | Add `logs.source` if missing                     |
| `add_usage_embedding_operation_kind_column` | –                       | Add `logs.embedding_operation_kind` if missing   |
| `add_usage_quantity_origin_column`          | –                       | Add `logs.quantity_origin` if missing            |
| `add_usage_cost_origin_column`              | –                       | Add `logs.cost_origin` if missing                |
| `add_usage_cache_token_columns`             | –                       | Add `logs.token_input_cache_read`/`_write` if missing |
| `add_cost_cache_price_columns`              | –                       | Add `costs.token_input_cache_read_cost`/`_write_cost` if missing |

> ⚠️ `init()` must run before any DB function. `run_cli()` wires this up via
> `load_dotenv()` + `load_config()` for you — but only for a command it
> recognises with the right argument count.

#### Read the output: a zero exit status is not success

Two current behaviours make the printed output, not the exit status, the signal:

- **An unrecognised command, or the wrong number of arguments, prints the help
  text and returns normally** — exit status `0`, nothing done, no database
  contacted (`run_cli()`, `database_pg.py:2500`; pinned by
  `tests/test_database_cli.py::test_unknown_command_shows_help_without_initializing`
  and `…::test_invalid_argument_count_shows_help_without_initializing`). A
  mistyped migration name is a silent no-op that looks like a success.
- **`init_db` catches every exception, rolls back and prints it** rather than
  re-raising (`database_pg.py:201-211`), so it exits `0` even when it did
  nothing. Confirm it printed `Database initialized successfully.` and not
  `An error occurred: …`.

The `add_*_column` commands are the exception: each raises `RuntimeError` when
the change was not committed (`database_pg.py:1043-1249`), so a genuine failure
there *does* surface as a non-zero exit.

### Initializing a new database

On a database with none of these tables, `init_db` creates the full
repository-defined schema in one go — `users`, `logs`, `costs`, `prompts`,
`feedback`, `rag_files`, `operational_events`, `analysis_briefs` and
`analysis_reports` (`init_db()`,
`database_pg.py:121-198`; the resulting shape is pinned by
`tests/test_database_schema_fresh.py`):

```bash
python3 -m infrastructure.database_pg init_db
```

No `add_*_column` command is needed afterwards: a table `init_db` has just
created already has every column.

### Upgrading an existing database

`init_db` is written entirely as `CREATE TABLE IF NOT EXISTS`. On a database
that already has a table, that statement is a **no-op for that table** — it
does not add columns to it. Re-running `init_db` on a long-lived instance
therefore creates only whole tables that are absent (this is how
`operational_events` arrives on an existing instance) and leaves every
pre-existing table exactly as it was.

The columns added to `logs`, `users` and `costs` since those tables were first
created are applied by the governed `add_*` commands:

```bash
python3 -m infrastructure.database_pg init_db   # creates operational_events if absent

python3 -m infrastructure.database_pg add_usage_service_column
python3 -m infrastructure.database_pg add_usage_request_id_column
python3 -m infrastructure.database_pg add_usage_duration_ms_column
python3 -m infrastructure.database_pg add_user_client_column
python3 -m infrastructure.database_pg add_usage_source_column
python3 -m infrastructure.database_pg add_usage_embedding_operation_kind_column
python3 -m infrastructure.database_pg add_usage_quantity_origin_column
python3 -m infrastructure.database_pg add_usage_cost_origin_column
python3 -m infrastructure.database_pg add_usage_cache_token_columns
python3 -m infrastructure.database_pg add_cost_cache_price_columns
```

That is the complete set: these ten are the only `add_column_if_missing()`
call sites in the module, covering `logs.service`, `logs.request_id`,
`logs.duration_ms`, `logs.source`, `logs.embedding_operation_kind`,
`logs.quantity_origin`, `logs.cost_origin`, `logs.token_input_cache_read`,
`logs.token_input_cache_write`, `costs.token_input_cache_read_cost`,
`costs.token_input_cache_write_cost` and `users.client`.

> ⚠️ Run the last two **before** deploying the prompt-cache accounting code:
> every token Usage row reads the `costs` cache prices and writes the `logs`
> cache counts, so on a database without those columns every token row fails
> to record (recording is fail-open: responses still succeed, the rows are lost).

#### Prompt-cache token accounting

`logs.token_input` is the total input. `token_input_cache_read` and
`token_input_cache_write` are the parts of it the provider read from or wrote
to its prompt cache, reported by LiteLLM on the DataChat, Agent chat,
interviewer and analysis-run flows (`llm/litellm_factory.py`
`CachedUsageLiteLLMModel`). NULL means the flow cannot observe them (the
LangChain flows). The cost is priced per part (`compute_token_cost()`): a
`costs` row whose cache prices are NULL prices cached tokens as normal input,
so its costs are exactly what they were before.

The listed order is the order the commands are declared in the source and in
`print_help()`. Each command targets one fixed table and column, is
independently idempotent, and no source or test establishes a dependency
between them, so the order above is a convention for reproducibility rather
than a constraint.

Each command is safe to re-run. `add_column_if_missing()`
(`database_pg.py:965`) fails closed: it executes `ALTER TABLE` only once the
column's absence has been positively established, verifies the result before
committing, and rolls back otherwise. Per command you will see one of:

- `<table>.<column> added.` — the column was created,
- `<table>.<column> already present, no change needed.` — nothing was done,
- a `RuntimeError` and a non-zero exit — inspection, DDL or post-DDL
  verification failed; do not treat the run as complete.

### What these checks do and do not prove

The existence checks behind `init_db` and every `add_*_column` command match on
**names only**:

- `init_db` relies on `CREATE TABLE IF NOT EXISTS`, which keys on the table
  name.
- `add_column_if_missing()` calls `build_check_column_exists_query()`
  (`database_methods.py:170`), a `SELECT 1 FROM information_schema.columns
  WHERE table_schema = %s AND table_name = %s AND column_name = %s`.

So `already present, no change needed.` means **a column of that name exists on
that table** — and nothing more. It is not evidence about that column's data
type, nullability, default, constraints, indexes, or collation, and a table
reported as existing is not thereby verified against the definition in
`init_db`. Nor does a clean run of every command above establish that a
long-lived database matches the repository-defined fresh schema: columns,
constraints, defaults or indexes that drifted, or that were added outside these
commands, are invisible to a name-only check and to `CREATE TABLE IF NOT
EXISTS`.

Confirming that an existing database actually conforms requires inspecting that
database's real schema directly, against `init_db()` as the reference. The
repository provides no command or test that performs that comparison — see
[§16](#16-deployment--cicd).

---

## 6. Running the Application

### Local development

From the repository root, after activating your intended virtualenv:

```bash
make run-local      # → http://127.0.0.1:5000
```

The `run-local` target in the root `Makefile` runs:

```bash
LOG_LEVEL=INFO gunicorn main:app -k gevent --workers 1 --worker-connections 10 \
           --timeout 300 --bind 127.0.0.1:5000
```

`127.0.0.1:5000` is the local address: the server is reachable only from your own
machine. This is a convenience for starting the app; it is not deployment
configuration, and it does not change Gunicorn's shutdown behaviour — Ctrl+C still
behaves as Gunicorn normally does, tracebacks included.

**Why Gunicorn/gevent and `LOG_LEVEL=INFO` locally.** Operational Persistence
records operational events as they are emitted while the app serves requests, so
what you see locally is only trustworthy if the app runs the same way it does when
deployed. The Flask dev server differs on both points that matter here: it does not
use the gevent worker that carries concurrent, long-running agent calls, and its
reloader/debug behaviour can restart or duplicate the process underneath a run.
Running the same single gevent worker as the `Dockerfile` keeps the concurrency
model identical, and `LOG_LEVEL=INFO` keeps the operational events visible —
at a coarser level they are filtered out and a check can look clean simply because
nothing was recorded.

The Flask dev server is still available with `python main.py` (`main.py:83`,
`debug=True`, port 5000) when you want the reloader and do not need Operational
Persistence checks. Either entry point sets `MPLBACKEND=Agg` (headless matplotlib),
relaxes pandas display limits, and initializes the `datachat.runtime` +
`agent_runs` loggers.

### Production (Docker / gunicorn)

The `Dockerfile` runs:

```bash
gunicorn main:app -k gevent --workers 1 --worker-connections 10 \
           --timeout 300 --bind 0.0.0.0:5000
```

One gevent worker handles concurrent long-running LLM calls; the 300 s timeout
accommodates slow agent runs. Build & run:

```bash
docker build -t pandino .
docker run -p 5000:5000 --env-file .env pandino
```

### CORS

`CORS(app)` is enabled globally (`main.py:57`) — all origins are allowed. To lock
this down, pass `origins=[...]` instead.

### Secrets requirement

`main.py:59` raises at startup if `ENCRYPTION_KEY` is unset, and assigns it to
`app.secret_key` (used for admin session cookies).

---

## 7. Layered Architecture In Depth

### 7.1 Routes (`routes/`)

Each file defines one `Blueprint` registered in `main.py`. A typical route follows
this contract:

1. Read headers (`X-API-KEY`, `X-USER-EMAIL`, optionally `X-USER-NAME`).
2. `assert_valid_api_key(api_key, user_email)` — aborts 403 if invalid/expired
   (`routes/utils.py:7`).
3. Fetch `get_user_tokens(user_email)` and compare against the operation's
   `*_TOKEN_COST`.
4. Delegate to a `services/*` function.
5. `log_token_usage(...)` (best-effort) and `edit_tokens(user, -cost)`.
6. Return JSON.

Blueprints:

| Blueprint       | File                   | Prefix   |
| --------------- | ---------------------- | -------- |
| `system_bp`     | `routes/system.py`     | `/`      |
| `auth_bp`       | `routes/auth.py`       | `/`      |
| `users_bp`      | `routes/users.py`      | `/`      |
| `reporting_bp`  | `routes/reporting.py`  | `/`      |
| `documents_bp`  | `routes/documents.py`  | `/`      |
| `multimodal_bp` | `routes/multimodal.py` | `/`      |
| `ingestion_bp`  | `routes/ingestion.py`  | `/`      |
| `rag_bp`        | `routes/rag.py`        | `/`      |
| `datachat_bp`   | `routes/datachat.py`   | `/`      |
| `interviewer_bp` | `routes/interviewer.py` | `/`     |
| `analyst_bp`    | `routes/analyst.py`    | `/`      |
| `admin_bp`      | `routes/admin.py`      | `/admin` |

### 7.2 Services (`services/`)

Pure-Python orchestration. Key services:

- **`completion_service.complete_chat()`** — classic RAG: retrieves vectors, builds a
  LangChain message list, invokes the model, detects "no information" fallbacks.
- **`agentchat_service.run_agentchat()`** — builds a Smolagents `CodeAgent` with a
  single `RetrieverTool`, enforces a JSON `{answer, follow_ups}` output, serializes
  the run via `utils/agent_serialization.py`.
- **`rag_ingestion_service.process_rag_file()`** — the ingestion pipeline. Dispatches
  on mimetype (text/markdown/pdf/audio/image), chunks with LangChain splitters
  (`chunk_size=900, overlap=100`), embeds, and stores in PGVector; also writes a
  `rag_files` tracking row.
- **`document_comparison_service.compare_documents()`** — coerces a strict
  `{score(1-100), summary, reasoning}` JSON contract out of the LLM.
- **`document_extraction_service.extract_document_text()`** — local extraction first,
  then OCR fallback for scanned PDFs (`MIN_EXTRACTED_TEXT_CHARS = 50`).
- **`analysis_brief_service.save_approved_brief()` / `get_brief()` / `list_briefs()`**
  — storage of the analysis briefs the user approved in an interview
  (`analysis_briefs` table). This is where the data analyst reads briefs from;
  `mark_brief_consumed()` flags a brief once a report was made from it.

### 7.3 Infrastructure (`infrastructure/`)

- **`ai.py`** — `choose_llm(provider, model, ...)` returns a LangChain
  `BaseChatModel` (Groq/OpenAI/Mistral/Google/Anthropic/Deepseek/Deepinfra/Together/
  OpenRouter/Ollama/Llama.cpp). `choose_emb_model()` returns embeddings.
  `describe_image()`, `extract_text_from_image()` (OCR), and `asr_response()`
  live here too.
- **`vector_store.py`** — `MauiVectorStore` wraps `langchain_postgres.PGVectorStore`.
  Similarity is computed as `1 - score` and filtered by `min_similarity`.
  Deduplication uses a deterministic `maui_id = f"{namespace}:{sha256(text)}"`.
- **`agent_manager.py`** — keeps active engines in an **in-memory** dict keyed by
  `(agent kind, API key)` (`activeEngines`), so a user can hold a DataChat session
  and an analysis interview at once (`getAgent`/`createAgent`/`deleteAgent` for
  DataChat, `getInterviewer`/`createInterviewer`/`deleteInterviewer` for the
  interviewer, `getAnalyst`/`createAnalyst`/`deleteAnalyst` for analysis runs). This
  means sessions are **per-process** —
  relevant when scaling horizontally (see [§16](#16-deployment--cicd)).
- **`prompt_utils.py`** — `load_prompt(title, default_text=...)` resolution order:
  **DB → in-code default → env var → ""**. `render_prompt(template, **kwargs)` substitutes
  strict `{identifier}` placeholders in one regex pass; every other brace stays
  literal.

### 7.4 DataChat (`datachat/`), the interviewer (`interviewer/`) and the analyst (`analyst/`)

See [§11](#11-datachat-engine), [§11b](#11b-analysis-interviewer) and [§11c](#11c-data-analyst).

### 7.5 Logging

- `utils/agent_logging.py` → `logs/agent_runs.log` (one JSON record per agent run:
  user, namespace, steps, tool_calls, token_usage, vectors_count, answer_excerpt).
- `utils/runtime_logging.py` → `datachat.runtime` logger to stdout (controlled by
  `DATACHAT_LOG_LEVEL`).
- Standard Flask logging for request errors.

---

## 8. HTTP API Reference

All protected endpoints validate the `X-API-KEY` header against
`X-USER-EMAIL` (or `username` in the body). Most deduct a token cost on success.

> **Interactive docs.** An admin-only Swagger UI is available at **`/admin/api-docs`**,
> backed by [`project_docs/openapi.yaml`](project_docs/openapi.yaml) (served as JSON via
> `/admin/openapi.json`). That spec is hand-maintained and mirrors this section — keep
> the two in sync when the API changes.

### System

| Method | Path      | Auth | Description       |
| ------ | --------- | ---- | ----------------- |
| `GET`  | `/`       | –    | Welcome string    |
| `GET`  | `/health` | –    | `{"status":"ok"}` |

### Authentication & users

| Method | Path                | Headers                                                                | Body                                                       | Description                                                                                                                                                                        |
| ------ | ------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `POST` | `/checkpandinouser` | `X-AUTH-TOKEN`, `X-USER-EMAIL`, `X-CLIENT`, (`X-GRAPHQL-URL` for Dino) | –                                                          | Validates the user against the external auth gateway (or Dino GraphQL), creates the user in Pandino if missing. Returns `{response:{user:{user_email, api_key, expiration_date}}}` |
| `POST` | `/validateapikey`   | `X-API-KEY`, `X-USER-EMAIL`                                            | –                                                          | 200 if the key is valid & unexpired, else 403                                                                                                                                      |
| `POST` | `/edittokens`       | `X-STRIPE-KEY` (must equal `STRIPE_SK_KEY`)                            | `{quantity, useremail}`                                    | Adds/removes tokens (Stripe-webhook style)                                                                                                                                         |
| `POST` | `/getusertokens`    | `X-API-KEY`, `X-USER-EMAIL`                                            | –                                                          | `{response:{tokens:N}}`                                                                                                                                                            |
| `POST` | `/feedback`         | `X-API-KEY`                                                            | `{username, question, answer, feedback, log_id?, source?}` | Stores positive/negative feedback; `feedback` ∈ {`positive`,`negative`}                                                                                                            |
| `POST` | `/buyreport`        | `X-API-KEY`, `X-USER-EMAIL`                                            | `{prompts:int}`                                            | Deducts `prompts` tokens                                                                                                                                                           |

### Reporting & documents

| Method | Path            | Headers                     | Body                                                                                                           | Returns                                                                     |
| ------ | --------------- | --------------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `POST` | `/prompt.txt`   | `X-API-KEY`                 | form: `prompt`, `username`, `language?`                                                                        | Plain-text LLM reply (content-type `text/plain`)                            |
| `POST` | `/compare_docs` | `X-API-KEY`, `X-USER-EMAIL` | multipart: `prompt`, `files[]`, `text_documents`(JSON), `file_roles`(JSON), `additional_context?`, `language?` | `{score, summary, reasoning}` JSON. Needs ≥2 documents (files and/or text). |

### Multimodal

| Method | Path                    | Headers                                     | Body                                              | Returns                                                                                        |
| ------ | ----------------------- | ------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `POST` | `/transcribe`           | `X-API-KEY`, `X-USER-EMAIL`, `X-USER-NAME`¹ | multipart `file` + `lang?`                        | Audio → Asr transcription; image → vision description; PDF/DOCX/RTF → extracted text. `{text}` |
| `POST` | `/audioformcompilation` | `X-API-KEY`, `X-USER-EMAIL`                 | `{name, exampledata, choices?, transcribedAudio}` | JSON object matching the supplied form schema                                                  |

> ¹ `/transcribe` enforces `X-USER-NAME` (400 if missing) but the handler never actually
> uses it (`routes/multimodal.py`) — unlike the DataChat endpoints, where `X-USER-NAME`
> keys the in-memory agent. It is documented as required only because the code requires it.

### RAG / Ingestion

| Method | Path               | Headers                   | Body                                                                                                 | Returns                                                                            |
| ------ | ------------------ | ------------------------- | ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `POST` | `/storeragfile`    | (Dino auth or `X-CLIENT`) | multipart: `file`, `url`, `namespace?`, `language?`, `authToken`, `graphqlUrl`/`userEmail`, `client` | `{status, file_id, namespace, chunk_count, language, tracking_saved}`              |
| `POST` | `/completion.json` | `X-API-KEY`               | `{chat, username, namespace?, language?, info?}`                                                     | `{answer, vectors, log_id?}` — classic RAG completion                              |
| `POST` | `/agentchat`       | `X-API-KEY`               | `{chat:[...], username, namespace?, language?}`                                                      | `{answer, follow_ups, vectors, tool_calls, metrics, debug, log_id?}` — agentic RAG |

Admin users can also manage indexed files at `/admin/rag-files`. Uploads reuse
`process_rag_file()`. Deletes submit `file_id` plus namespace to
`database_pg.delete_rag_file()`, which validates the normalized namespace before
deleting chunks from the namespace PGVector table and the `rag_files` tracking row
in one transaction.

### DataChat (conversational CSV analysis)

A session is: **start → N× chat → end**.

| Method | Path             | Headers                                    | Body                                                         | Returns                                             |
| ------ | ---------------- | ------------------------------------------ | ------------------------------------------------------------ | --------------------------------------------------- |
| `POST` | `/startdatachat` | `X-API-KEY`, `X-USER-EMAIL`, `X-USER-NAME` | multipart: `file` (CSV — required unless the SQL datasource is enabled), `model_name?`, `llm_type?`, `lang?` | `{Agent active:"active", suggested_questions?}`     |
| `POST` | `/datachat`      | `X-API-KEY`, `X-USER-EMAIL`                | `{chat:"..."}`                                               | `{response:{type, value}, explanation, log_id?}`    |
| `POST` | `/enddatachat`   | `X-API-KEY`, `X-USER-EMAIL`, `X-USER-NAME` | –                                                            | Deletes the in-memory agent and cleans up plot dirs |

#### Example: full DataChat session

```bash
# 1) Start
curl -X POST http://127.0.0.1:5000/startdatachat \
  -H "X-API-KEY: $KEY" -H "X-USER-EMAIL: me@example.com" -H "X-USER-NAME: Me User" \
  -F "file=@data.csv" -F "lang=ENG"

# 2) Ask
curl -X POST http://127.0.0.1:5000/datachat \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $KEY" -H "X-USER-EMAIL: me@example.com" \
  -d '{"chat":"What is the average sales by region?"}'

# 3) End
curl -X POST http://127.0.0.1:5000/enddatachat \
  -H "X-API-KEY: $KEY" -H "X-USER-EMAIL: me@example.com" -H "X-USER-NAME: Me User"
```

#### Example: agentic RAG

```bash
curl -X POST http://127.0.0.1:5000/agentchat \
  -H "Content-Type: application/json" -H "X-API-KEY: $KEY" \
  -d '{"chat":["What is the main topic of the training material?"],
       "username":"me@example.com","namespace":"Dino","language":"ITA"}'
```

### Analysis interviewer (analysis design → approved brief)

A session is: **start (welcome + goal question) → answer the goal → N× answer →
brief draft → approve | revise (back to answering) | decline**. Approve and decline
close the session; `/end-analysis-interview` closes it at any point. The SQL datasource
must be enabled. See [§11b](#11b-analysis-interviewer).

| Method | Path                        | Headers                                    | Body                                                                                   | Returns                                                                                   |
| ------ | --------------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| `POST` | `/start-analysis-interview` | `X-API-KEY`, `X-USER-EMAIL`, `X-USER-NAME` | JSON or form: `lang?`                                                                  | `{Agent active:"active", welcome}` (ends with the goal question). 400 when the SQL datasource is disabled |
| `POST` | `/analysis-interview`       | `X-API-KEY`, `X-USER-EMAIL`                | `{answer:"..."}` · `{action:"approve"}` · `{action:"revise", answer?:"what to change"}` · `{action:"decline"}` | `{response:{type, value}}`; on approval also `brief_id` and `analysis`                    |
| `POST` | `/end-analysis-interview`   | `X-API-KEY`, `X-USER-EMAIL`, `X-USER-NAME` | –                                                                                      | Deletes the in-memory interviewer                                                         |
| `GET`  | `/analysis-briefs`          | `X-API-KEY`, `X-USER-EMAIL`                | `?status=ready\|consumed\|archived` `&limit=` (default 50, max 200)                    | `{briefs:[{id, user_email, name, status, approved_at}]}`, the caller's, newest first; 500 `BRIEFS_UNAVAILABLE` |
| `GET`  | `/analysis-brief`           | `X-API-KEY`, `X-USER-EMAIL`                | `?brief_id=`                                                                           | `{brief:{id, user_email, name, brief, prompt_text, transcript, model, provider, status, approved_at, created_at}}`, to its owner only; 404 `BRIEF_NOT_FOUND` |

`response.type` is one of:

- `question` — `value: {text, topic}`: exactly one question per turn, `topic` ∈
  goal/data/scope/report.
- `brief_draft` — `value: {summary, brief, prompt_text}`. **Not stored.** Decide on it
  with `approve`, `revise` (keep working on it) or `decline`; a plain answer is refused.
- `brief` — the approved brief, same `value` shape; it is now stored, `brief_id` is
  returned, the data analyst starts on it and the session is closed. `analysis` is
  `{run_id, status}`, or `{error, code}` when the analysis could not start
  (`NOT_ENOUGH_TOKENS`, `ANALYSIS_BUSY`, ...): the approval stands anyway, and the brief
  can be run later with `/start-analysis`.
- `declined` — `value: {}`; nothing stored, the session is closed.
- `error` — `value: {message, code}`. `NO_PENDING_DRAFT` and `DRAFT_PENDING` answer
  400, `MISSING_CONFIG` 500; a turn that went wrong (`INVALID_OUTPUT`, `RUN_FAILED`,
  `AGENT_ERROR`) answers 200 and can be retried. No tokens are spent.

Tokens (`INTERVIEWER_TOKEN_COST`) are spent on every usable `answer` / `revise` turn.
Starting is free (but needs the tokens for one turn); approve and decline make no
model call and spend none.

#### Example: full interview

```bash
H=(-H "Content-Type: application/json" -H "X-API-KEY: $KEY" -H "X-USER-EMAIL: me@example.com" -H "X-USER-NAME: Me User")

# 1) Start: returns the welcome, which asks for the goal
curl -X POST http://127.0.0.1:5000/start-analysis-interview "${H[@]}" -d '{"lang":"ENG"}'

# 2) State the goal: returns the first question
curl -X POST http://127.0.0.1:5000/analysis-interview "${H[@]}" \
  -d '{"answer":"Revenue trends by product family for next year budget"}'

# 3) Answer (repeat): one question at a time, until a brief_draft comes back
curl -X POST http://127.0.0.1:5000/analysis-interview "${H[@]}" \
  -d '{"answer":"Last three years, monthly, excluding cancelled orders"}'

# 4a) Not right? Keep working on it: a follow-up question, then a refined draft
curl -X POST http://127.0.0.1:5000/analysis-interview "${H[@]}" \
  -d '{"action":"revise","answer":"Split by region too"}'

# 4b) Approve: stored, returns brief_id, starts the analyst (analysis.run_id), session closed
curl -X POST http://127.0.0.1:5000/analysis-interview "${H[@]}" -d '{"action":"approve"}'

# 4c) ...or decline: nothing stored, session closed
curl -X POST http://127.0.0.1:5000/analysis-interview "${H[@]}" -d '{"action":"decline"}'

# Abandon at any point
curl -X POST http://127.0.0.1:5000/end-analysis-interview "${H[@]}"
```

### Data analyst (approved brief → HTML report)

An analysis runs in the background: start it, poll its status, fetch the report. One
run per API key at a time. The SQL datasource must be enabled. See
[§11c](#11c-data-analyst).

| Method | Path               | Headers                     | Body / query           | Returns                                                                                   |
| ------ | ------------------ | --------------------------- | ---------------------- | ----------------------------------------------------------------------------------------- |
| `POST` | `/start-analysis`  | `X-API-KEY`, `X-USER-EMAIL` | `{brief_id}`           | `{analysis:{run_id, status}}`; errors `{analysis:{error, code}}`: `BRIEF_NOT_FOUND` 404, `ANALYSIS_BUSY` 409, `SQL_UNAVAILABLE` 400, `NOT_ENOUGH_TOKENS` 500 |
| `GET`  | `/analysis-status` | `X-API-KEY`, `X-USER-EMAIL` | `?since=<next_since>`  | `{run_id, brief_id, status, current_task, tasks_done, tasks_total, error, report_ready, events[], next_since}`; 404 `NO_ANALYSIS` |
| `GET`  | `/analysis-report` | `X-API-KEY`, `X-USER-EMAIL` | `?run_id=`             | `{report:{id, run_id, brief_id, user_email, title, status, metadata, plan, state, html, started_at, finished_at, created_at, updated_at}}`: the whole run, `html` null until the report exists, to its owner only; 404 `NO_REPORT` |
| `GET`  | `/analysis-report-html` | `X-API-KEY`, `X-USER-EMAIL` | `?run_id=`        | The report (`text/html`), to its owner only; 404 `NO_REPORT`                              |
| `POST` | `/end-analysis`    | `X-API-KEY`, `X-USER-EMAIL` | –                      | `{run_id, status}`: cancels the run if still going and forgets it; 404 `NO_ANALYSIS`      |

`status` is `queued → planning → running → charting → writing_report → completed`, or
`failed` / `cancelled`. Each event is `{seq, ts, type, message, task_id?, data?}`, `type`
one of `run_started`, `plan_started`, `plan_ready` (`data: {tasks, exploratory, charts,
planner, planner_error}`), `task_started`, `step` (`data: {step, tools, error}`: the tools the step
called, never its data or SQL), `insight` (the text of a finding), `task_retry`,
`task_completed`, `task_failed`, `charts_started`, `charts_saved` (`data: {charts,
tables, skipped}`), `charts_failed`, `report_started`, `report_saved`, `run_completed`,
`run_failed`, `run_cancelled`. Pass the last
`next_since` back as `since` to receive only new events; poll every few seconds until
`status` is final.

`ANALYST_TOKEN_COST` is spent when the run starts.

```bash
curl -X POST http://127.0.0.1:5000/start-analysis "${H[@]}" -d '{"brief_id":42}'
curl "http://127.0.0.1:5000/analysis-status?since=0" "${H[@]}"
curl "http://127.0.0.1:5000/analysis-report?run_id=20261014_101500_b42_a1b2c3" "${H[@]}"
curl "http://127.0.0.1:5000/analysis-report-html?run_id=20261014_101500_b42_a1b2c3" "${H[@]}" -o report.html
```

### Response shape — DataChat `response`

`normalize_datachat_response()` (`datachat/output_normalizer.py:86`) always returns:

```json
{ "type": "str|dataframe|image|dict|text_and_image", "value": <str|list|base64> }
```

The `type` tells the client how to render `value` (e.g. `image` → base64 PNG).

---

## 9. Authentication, Users & Tokens

### Authentication models

Pandino uses **four** distinct auth surfaces — not every endpoint needs `X-API-KEY`:

1. **Pandino API key** (`X-API-KEY` + a user identity): validated by
   `database_pg.validate_api_key()`. Keys are stored Fernet-encrypted; the plaintext
   must match and `date_valid_until` must be in the future. The identity is supplied via
   the `X-USER-EMAIL` header on most endpoints, or a `username`/`useremail` field in the
   JSON body on some (`/feedback`, `/completion.json`, `/agentchat`; `/edittokens` uses
   `useremail`). This covers the end-user feature endpoints.
2. **External auth gateway** (used by `/checkpandinouser` and `/storeragfile`):
   - `client == "dino"` → Dino GraphQL probe (`infrastructure/dino.py`)
   - otherwise → `AUTH_GATEWAY_URL` POST (`infrastructure/external_auth.py`)

   `/checkpandinouser` is also how a Pandino API key is first minted (you can't send a key
   you don't have yet).

3. **Stripe shared secret** (`X-STRIPE-KEY` must equal `STRIPE_SK_KEY`): guards
   `/edittokens` only. This is a machine-to-machine billing webhook, not a user call.
4. **Admin session cookie** (`admin_required`, bcrypt login at `/admin/login`): guards the
   whole `/admin/*` area, including the API-docs page. See [§13](#13-admin-panel).

Fully public endpoints (`/`, `/health`) use no auth at all.

`assert_valid_api_key()` (`routes/utils.py`) is the canonical guard for model #1 — call it
at the top of every protected route. It `abort(403)`s on failure.

### Token accounting

- Every billable operation has a `*_TOKEN_COST` config value.
- Routes check `get_user_tokens()` **before** running; if `cost > tokens`, the
  request is rejected (500 or 403 depending on endpoint).
- On success, `edit_tokens(user, -cost)` debits and `log_token_usage(...)` records
  the actual input/output tokens + computed money cost (from the `costs` table) into
  `logs`. The new `log_id` is echoed back in the response where relevant.
- `/edittokens` is the Stripe-webhook entry point (protected by `STRIPE_SK_KEY`
  instead of an API key) and is how users top up.

---

## 10. RAG / Vector Store

### Storage

Pandino uses **PGVector** (via `langchain_postgres.PGVectorStore`). Each _namespace_
maps to its own table (normalized to lowercase, `-`→`_`). Tables are created on
demand by `ensure_pgvector_namespace_ready()` the first time a namespace is ingested.

### Ingestion (`/storeragfile`)

`services/rag_ingestion_service.process_rag_file()` handles, by mimetype:

| Type              | Strategy                                                          |
| ----------------- | ----------------------------------------------------------------- |
| `text/plain`      | `RecursiveCharacterTextSplitter(900/100)`                         |
| `text/markdown`   | `MarkdownTextSplitter(900/100)`                                   |
| `application/pdf` | `pymupdf4llm.to_markdown` then markdown split (per-page metadata) |
| `audio/*`         | DeepInfra Asr → segments merged to ~900 chars                     |
| `image/*`         | Vision model → single-chunk description                           |

Each chunk gets metadata `{url, source, file_id, page?, start_time?, language?}` and
a deterministic `maui_id` so re-ingestion is idempotent (duplicates are skipped in
`store_paragraphs()`).

### Retrieval

Two consumers:

- **`completion_service`** (`/completion.json`) — retrieves vectors, injects them
  into the prompt as `RELEVANT CONTEXT`, then runs a normal LangChain chat.
- **`agentchat_service`** (`/agentchat`) — gives a Smolagents `CodeAgent` a
  `RetrieverTool` and lets the model decide when/what to retrieve.

`RAG_TOP_K` and `RAG_MIN_SIM` control result count and the similarity floor
(similarity = `1 - pgvector_distance`).

---

## 11. DataChat Engine

DataChat is the "chat with your CSV" feature. Implementation lives in `datachat/`.

### Engine interface

`DataChatEngine` (`datachat/engine_interface.py`) is a `Protocol` with three methods:

```python
def bootstrap(self, lang: str) -> EngineBootstrapResult  # suggested questions HTML
def chat(self, message: str, request_id: str | None = None) -> Any
def close(self) -> None
```

### Active implementation: `SmolagentsEngine`

`datachat/smolagents_engine.py` builds a Smolagents `CodeAgent` with **11 tools**
(`datachat/tools/`): `describe`, `missing_values`, `unique_values`, `correlation`,
`sample_rows`, `top_rows`, `filter_rows`, `row_count`, `aggregate`, `plot`, `trend`,
**plus the optional `sql_engine`** when the SQL datasource is enabled (see below).

Notable behaviors:

- **Contract enforcement.** The agent's final answer must be a JSON object with a
  `kind` ∈ `{text, table, image_path, error}`. The `final_answer_checks` guardrail
  (`_check_final_answer`) validates this; answers that still get through invalid fall
  back to a safe `{kind:"text"}` payload (`_coerce_final_payload`).
  The guard **raises** rather than returning `False`: smolagents interpolates whatever
  is raised into the step error it replays to the model, so returning `False` reaches
  the model as `"failed with error:"` and nothing it can act on. A rejected answer is
  not a failed run — the step error goes into memory and the agent gets another step.
- **Empty answers are verified, not forwarded.** A `table` payload with no rows is
  rejected once per question (`_MAX_EMPTY_FINAL_REJECTIONS`), with guidance to re-check
  the filter values against the data before concluding anything. Zero rows is far more
  often a filter written with the wrong value than data that is genuinely absent, and
  the query was valid, so no other layer sees a problem. The budget is one, deliberately:
  an empty result is a legitimate answer to "which clients lost money?", so the guard
  buys a verification round rather than forbidding the answer — and the rejection points
  at `kind="text"` as the way to report emptiness with an explanation attached.
  `sql_engine` adds the same nudge in `meta.hint` the moment a query returns nothing,
  which is earlier and usually enough on its own. Once the budget is spent the answer is
  forwarded **as it stands**: an empty `table` is returned as an empty `table`, never
  rewritten into `text`. The response `kind` is a contract with the caller, and how an
  empty result is presented is the client's decision, not the engine's.
- **Config from env.** Reads `DATACHAT_PROVIDER`, `DATACHAT_MODEL`,
  `DATACHAT_MAX_STEPS` directly (it does not receive `AppConfig`).
- **Plot isolation.** Each session gets a unique plots dir
  (`$DATACHAT_PLOTS_DIR/<user>/<session>`), cleaned up on `close()`.
- **Observability.** Emits `chat_start` / `chat_end` / `final_answer_check` /
  `cleanup_result` structured lines to the `datachat.runtime` logger.

### Output pipeline

```
engine.chat() → raw output
   → adapt_engine_output()          # coerce to {kind,...} contract
   → normalize_datachat_response()  # → stable {type, value} for Dino client
```

### Lifecycle

Engines are kept in `infrastructure/agent_manager.activeEngines` (dict keyed by
`(agent kind, API key)`). `/startdatachat` creates, `/datachat` reuses, `/enddatachat` removes. Because
state is in-process memory, **sticky routing is required in production** when running
multiple gunicorn/gunicorn-gevent workers (the Dockerfile uses a single worker to
avoid this).

### SQL datasource (optional)

Off unless `DATACHAT_SQL_ENABLED` is truthy. When on, the agent gets one extra tool,
`sql_engine`, and the system prompt gains the `data_chat_sql_addendum` block, which
carries the database schema in full. With the flag off the tool list and the prompt are
identical to before the feature existed, and no connection is ever attempted.

**Schema discovery is not a tool.** `datachat/schema_snapshot_loader.py` is the SQL
counterpart of `dataset_loader.py`: just as an uploaded CSV is loaded once and its
columns rendered into the prompt, the SQL schema is reflected once and rendered into
the prompt. The agent is therefore *told* what exists instead of spending turns asking,
and `chat()`'s `reset=True` cannot throw that knowledge away between messages.

The snapshot is cached **process-wide** with a TTL (`DATACHAT_SQL_SCHEMA_TTL_S`),
following the same module-global pattern as the shared engine, because the one-shot
chat routes build and dispose an agent per request — a per-agent cache would re-reflect
the whole database every time. `invalidate_snapshot()` forces a rebuild after a schema
change.

**Identifier case is repaired, not left to the model.** PostgreSQL folds every unquoted
identifier to lowercase, and this database is overwhelmingly mixed-case: 34 of 41 relations
and 214 of 272 distinct column names only resolve when quoted. An agent writing
`FROM Trasporti` gets `42P01 relation "trasporti" does not exist` — a failure no amount of
schema detail prevents, because the name it used *was* correct.

`datachat/sql_identifiers.py` rewrites bare identifiers to their real, quoted spelling
before `sql_guard` validates the query, and the tool executes the same string it validated,
so the guard's "the AST checked is the AST that runs" property is untouched. The split
inside the rewriter is the whole design:

- **The AST decides what may be rewritten** — only an unquoted `Identifier` in relation or
  column position. This is default-deny, and it has to be: `count`, `sum` and the `YEAR` of
  `EXTRACT(YEAR FROM d)` are all bare `VAR` tokens that are not column references, and this
  schema has a `Data` column that collides with exactly that class of word. Deciding from
  tokens alone would be default-allow and would corrupt those queries.
- **The tokens decide where to cut** — only the tokenizer reports source offsets, so it
  supplies the spans. sqlglot expressions carry no positional metadata.

Because only identifier spans are replaced, string literals, comments and already-quoted
names survive byte-for-byte; none of them needs a rule of its own. The rewriter is total and
fails open: anything unparseable, multi-statement or doubtful is returned unchanged for the
guard to reject with a proper message.

Two classes of name are deliberately left alone. Names already all-lowercase need no quoting,
which keeps the rewrite off the materialized views entirely. And names that resolve to more
than one spelling are ambiguous: this schema holds both `Anno` and `anno`, both `Cliente` and
`cliente`. Columns are therefore resolved **against the relations the query actually
references**, which settles it in both directions — `anno` becomes `"Anno"` in a `Budgets`
query and stays bare in a `report_mensile` one. Only a query joining both is genuinely
ambiguous, and there the name is left for the agent to quote from the schema, which is
rendered fully quoted for that reason. `sql_tool_utils.sql_error` closes the loop by
suggesting the real spelling on a 42P01/42703.

**The snapshot carries example values, not just names and types.** Names and types say
nothing about how a column is *written*, and that is where SQL agents actually fail: a
period column holding `'202607'` rather than `'07'`, or a customer label living in
`descrizione_cliente` while `id_cliente` holds an opaque code. Guessing either wrong
returns zero rows, not an error, so nothing downstream can catch it. Each visible
relation is therefore sampled once during reflection — a single
`SELECT CAST(col AS text), ... LIMIT DATACHAT_SQL_SCHEMA_PROFILE_SAMPLE_ROWS` — and the
distinct values are rendered as an `e.g.` line under the relation.

Sampling, not `SELECT DISTINCT`: a plain `LIMIT` short-circuits, whereas `DISTINCT ...
LIMIT n` sits behind a hash aggregate that reads the relation first, and this runs across
every relation on the first request of each TTL. The cost of that choice is that the
result is a *sample*, so the rendered schema says so explicitly — without that caveat the
agent reads the sample as the column's domain and starts reporting data as missing
because it did not appear in a handful of rows. Only text, boolean and date-like columns
are sampled; a `NUMERIC` measure has no spelling to get wrong and would only spend prompt
budget. A sample that fails or times out costs that relation its examples, never the
snapshot: losing the hints is survivable, losing the schema is not.

`SqlDatasource.reflect_schema()` does the whole schema in one connection using
SQLAlchemy's `get_multi_*` API, so cost is a fixed number of round trips rather than one
connection per relation. Note `get_multi_*` defaults to `ObjectKind.TABLE`: views and
materialized views are only reflected when `DATACHAT_SQL_INCLUDE_VIEWS` widens the kind
to `ObjectKind.ANY`. Tables, views and materialized views stay three separate listings —
`list_tables()` does **not** fold views in — but share everything downstream: one
allow/denylist namespace and one `sql_engine`, since a view is read exactly like a table
in a `SELECT`.

The loader applies the allow/denylist, so a hidden relation never reaches the prompt.
A foreign key pointing at a hidden relation is dropped too — rendering it would disclose
the name the rules exist to conceal. Rendering is compact (`name(col:type PK, ...)` plus
one line per foreign key); nullability is deliberately omitted as it rarely changes the
`SELECT` the model writes. If the rendering exceeds `DATACHAT_SQL_SCHEMA_MAX_CHARS` it
degrades to relation names only, so a schema growing over time cannot silently inflate
every request.

If reflection fails, the agent is built **without** `sql_engine` and without any schema
text: one that can write SQL but was never told the schema is worse than one with no SQL
at all. The app still boots, and the CSV path is unaffected.

`REFRESH MATERIALIZED VIEW` needs no special handling: `Refresh` is already in the
guard's `_FORBIDDEN_NODE_NAMES`, so a matview can be read but never refreshed.

This is **always a dedicated database** (`DATACHAT_DB_*`). It never falls back to the
application database, which the agent reaches through its own tools.

`sql_engine` is read-only through four independent layers:

1. **Database role.** Grant the `DATACHAT_DB_USER` role nothing but `CONNECT`,
   `USAGE` and `SELECT` — see §16. Every layer below is application-level and
   therefore bypassable by a bug; grants are not.
2. **Session settings.** `datachat/sql_datasource.py` passes
   `default_transaction_read_only=on`, `statement_timeout`,
   `idle_in_transaction_session_timeout` and `search_path` through libpq's `options`,
   so they apply from connection establishment and cover schema reflection too.
3. **Transaction mode.** `execution_options={"postgresql_readonly": True}` makes
   SQLAlchemy open every transaction as `BEGIN ... READ ONLY`, leaving no window for a
   statement to run first. Never set `isolation_level="AUTOCOMMIT"` on this engine — it
   suppresses the implicit `BEGIN` and defeats this layer.
4. **Statement validation.** `datachat/sql_guard.validate_select()` parses with sqlglot
   and admits only a single `SELECT`/`WITH`/set-operation, with no write, session-changing
   or `Command` node anywhere in the tree, no filesystem/`dblink`/`pg_sleep` function, and
   no table outside the allow/denylist. Rejected queries never reach the database.

Layer 4 is not redundant: psycopg3 sends parameterless queries over the *simple* query
protocol, so `SELECT 1; DROP TABLE t` would genuinely submit both statements. It is also
the only layer that can enforce the table lists. Note that the AST check sees table
names, so a permitted view over a denied table still reads it — which is why layer 1
is the production answer.

Results are capped by `DATACHAT_SQL_MAX_ROWS` / `MAX_COLUMNS` / `MAX_CELL_CHARS`. Rows
come through a server-side cursor and are cut at the fetch, never by rewriting the SQL,
so memory is bounded whatever the query matches. Truncation is reported in
`meta.truncated`; there is deliberately no total row count, since knowing it would cost
a second `COUNT(*)`.

`DATACHAT_SQL_ALLOWED_TABLES` and `DATACHAT_SQL_DENIED_TABLES` are both empty by
default. The allowlist wins when non-empty; otherwise the denylist applies. Despite the
names, the lists are **one namespace covering tables, views and materialized views**:
the guard collects bare identifiers from `exp.Table` nodes, which is what a view name in
a `FROM` parses to, so a separate view list could not be enforced anyway. Scoping is
enforced in two places: the schema snapshot rendered into the prompt leaves hidden
relations out, so the agent never learns they exist; and the guard rejects them.

The engine is a lazily built, process-wide singleton. `sql_datasource.init(config)`
does no I/O, so an unreachable database cannot block startup. **`SmolagentsEngine.close()`
must not dispose it** — the pool is shared by every session, so one user's
`/enddatachat` would drop another user's connections.

### Adding a new tool

1. Create `datachat/tools/my_tool.py` subclassing `smolagents.Tool`.
2. Declare `name`, `description`, `inputs`, `output_type`.
3. Implement `forward(...)` returning a `{kind, ...}` contract dict.
4. Instantiate it in `SmolagentsEngine._build_agent()` — or in `_sql_tools()` for a
   SQL tool.

Before adding a tool, check whether it is really a tool. A tool is for something the
model *chooses* to do, with arguments it picks. Facts the agent always needs and that
take no meaningful arguments — the dataset's columns, the database schema — belong in
the system prompt: load them once (see `dataset_loader.py` and
`schema_snapshot_loader.py`) and render them into the instructions. Making them tools
costs a turn per question and, because `chat()` runs with `reset=True`, the answer is
discarded before the next message.

---

## 11b. Analysis Interviewer

The interviewer is the first step of the data-analyst pipeline: it interviews the user
about the analysis they want and produces an **analysis brief** — a detailed,
validated specification that the (upcoming) data-analyst agent will execute to produce
an HTML report. Implementation lives in `interviewer/`;
endpoints in `routes/interviewer.py` ([§8](#8-http-api-reference)).

### Engine: `InterviewerEngine`

`interviewer/engine.py` subclasses `SmolagentsEngineBase` (`datachat/smolagents_base.py`):
model construction, the single SQL gate (`_sql_addendum()` → `datachat/sql_prompt.py`,
which renders the schema snapshot and derives the identifier index from that same
snapshot), `_build_agent()` with `final_answer_checks` and the agent run
(`_run_agent()`, always `reset=True`); the engine-specific parts are hooks
(`_init_config()`, `_build_instructions()`, `_extra_tools()`, `_requirements_met()`,
`_check_final_answer()`). The JSON final-answer contract helpers live in
`datachat/final_answer_contract.py`, parametrized by a map of `kind` → validator.
DataChat's `SmolagentsEngine` does not use this base yet. The interviewer reads the
**same SQL datasource as DataChat through the same guarded `sql_engine`** (read-only
transaction, `sql_guard`, row/column/cell caps, identifier case repair, allow/deny
scoping). Its tools are `sql_engine` and `record_finding`. It requires the SQL
datasource: with the datasource disabled or unreflectable, `_requirements_met()` is
false, the engine is not configured, and `/start-analysis-interview` refuses to start.
Its config is `AppConfig.interviewer` (`InterviewerConfig`), passed in by the factory.

### State across turns

Like DataChat, every agent run starts on a fresh memory (`reset=True`): query results
would otherwise pile up in the context. What must survive lives in `InterviewState`
(`interviewer/state.py`) and is rendered into each turn's task (`interviewer_turn`):
the transcript (questions with their topic, answers, drafts, rejections), the data
findings the agent saved with `record_finding` (capped by `INTERVIEWER_MAX_NOTES`), the
drafts the user sent back with their feedback, and the turn counter.

The state opens with a **fixed goal question** (`record_opening_question`), the one the
bootstrap welcome ends with (`interviewer/bootstrap_static.py`, `get_opening_question`):
the user's first answer replies to it, and it counts as an answered `goal` question.

### Turns and the final-answer contract

Each turn ends with one JSON object: `{"kind":"question","text","topic"}` (exactly
**one** question, topic ∈ goal/data/scope/report), `{"kind":"brief_draft",
"summary","brief"}`, or `{"kind":"error","message"}`. `_check_final_answer` raises with
the reason — which smolagents replays to the model — when:

- the contract is broken, including a `questions` list (`ONE_QUESTION_ONLY`), even of
  one item;
- a draft comes **before the minimum interview**: fewer than
  `INTERVIEWER_MIN_QUESTIONS` (default and floor 4, the opening question included)
  questions asked *and answered*, or none of them about the `goal` or none about the
  `data`;
- a draft comes, after the user asked for more work on one, **before any follow-up
  question has been answered**;
- the brief fails `validate_brief()`.

The same checks run again on the run's output in `chat()`, because at `max_steps`
smolagents returns a final answer the guard never saw; such an answer becomes an
`INVALID_OUTPUT` error, never a draft. `INTERVIEWER_MAX_TURNS` is a per-round budget:
once reached, and only once the minimum interview is met, the task tells the agent to
propose a draft.

### Approval flow

The model can only **propose**. While a draft is pending, a plain answer is refused
(`DRAFT_PENDING`): the user must decide.

- **approve** (`approve()`, no model call) → the draft becomes the brief; the route
  stores it first (`analysis_brief_service.save_approved_brief()`), so a failed insert
  leaves the draft pending for another try. Once stored, the session is closed.
- **revise** — "keep working on it" (`reject(feedback)`) → the draft and the feedback
  are kept, a refinement round opens, and the agent must ask a follow-up question
  before it can propose a refined draft;
- **decline** (no model call) → nothing is stored and the session is closed.

**Hand-off to the data analyst.** Once the brief is stored, `_approve` passes its
`brief_id` to `analyst.service.start_analysis()` before the session is closed: the
analyst loads the row through `analysis_brief_service.get_brief()`, runs it in the
background ([§11c](#11c-data-analyst)) and marks it `consumed` when the report is
ready. If the analysis cannot start, the approval still stands and the response's
`analysis` says why.

### Usage accounting and turn diagnostics

Every `/analysis-interview` turn that actually ran the model is recorded as one Usage
row with `service="/analysis-interview"`, taken from the run trace the engine keeps
(`InterviewerEngine.get_last_trace()`, cleared at the start of each `chat()`/`reject()`
so a call refused before any model run cannot hand back the previous turn's run). The
trace is kept **before** the answer is judged: a turn whose answer the final-answer
contract turns down has still consumed tokens and is recorded. A turn that ran no model
(`approve`, `decline`) or whose run raised leaves no trace and records nothing. Token
counts absent from the trace are `None` and recorded as zero; a failed user lookup skips
recording and leaves both the response and the token debit untouched. The same trace is
written to the `agent_runs` audit channel.

The route also logs its lifecycle on the dedicated `datachat.runtime` channel:
`interviewer_request_start`, `interviewer_engine_done`, `interviewer_trace_status`
(whether the trace was present, and whether the audit write and the Usage write
succeeded) and a terminal `interviewer_request_end` with status, HTTP status, total
duration, action and error code — emitted on every early-return rejection too. That
channel does **not** propagate to the root logger; the audit and accounting failure
warnings use the module logger and do. The other four interviewer endpoints have no
diagnostics of their own.

### The brief

`interviewer/brief.py` defines the shape (see its module docstring): `name,
description, category, tags, language, audience, business_context, data_scope
{relations[{name, columns, role}], joins, filters, time_range, granularity,
sql_hints}, data_notes, mission, sub_tasks[{id, name, order, depends_on, mission,
outputs{required, optional}}], metrics_config, report{format, sections, charts, tone,
length}, open_questions`.

`validate_brief(brief, identifiers)` checks it against the schema and against the
database the interviewer was shown: every relation and column must exist, every
`sql_hints` query must pass `sql_guard.validate_select` and read only visible relations,
`depends_on` must point to earlier tasks, the last task must be `final_summary`, and
`metrics_config` keys must match sub-task output keys exactly. All errors are returned
at once. `render_brief_prompt(brief)` derives the prompt text for the data analyst;
both are stored in `analysis_briefs` together with the interview transcript.

---

## 11c. Data Analyst

The analyst runs an approved brief against the SQL datasource and writes an HTML
report. Code in `analyst/` (a step-by-step guide is in `analyst/README.md`); endpoints in
`routes/analyst.py` ([§8](#8-http-api-reference)). It's structured as a multi-agent
layout: small agents with small contexts, each doing one part.

### Any brief, one plan

A brief is written by the interviewer's model, so **its structure is not guaranteed**:
keys get renamed, nested, dropped or added. The analyst never relies on them. A planner
turns the brief into a **plan** (`analyst/plan.py`) with one fixed shape — `title`,
`language`, `audience`, `relations`, `tasks[{id, name, mission, depends_on, outputs,
exploratory}]`, `charts[{id, description}]`, `report{sections, tone, length}`,
`metrics_config` — and every later step reads the plan only. The brief itself reaches
the task agents as context text (`brief_context_text`: every key except tasks, charts,
report and metrics, whatever they are called).

- `validate_plan()` is the planner's guard: unique snake_case ids, dependencies on
  earlier tasks only, outputs present and unique, at most `ANALYST_MAX_EXTRA_TASKS`
  exploratory tasks, no task of the brief depending on an exploratory one, real
  relations, at least one chart, `metrics_config` keys equal to output keys, and every
  task id the brief defined kept.
- `plan_from_brief()` is the fallback when the planner fails: plain code that finds
  tasks, charts, sections and language under any of their usual names (one level down
  too), fills in what is missing, and always returns a valid plan. No brief stops a run.

### Orchestration

`analyst/orchestrator.py` (`Orchestrator.execute()`, run by `run_analysis()` in a
background thread started by `analyst.service.start_analysis()`):

1. loads the brief (owned by the user), whatever its shape;
2. **plans**: `PlannerAgentEngine`, else `plan_from_brief`; saves the run row with its plan;
3. runs the tasks in plan order, each with a **fresh `TaskAgentEngine`**. A task whose
   agent failed or left a required output unsaved is retried (`ANALYST_TASK_RETRIES`;
   exploratory tasks get one attempt only); the retry is told what the failed attempt left
   and resumes from its variables, placed in its namespace. Three steps before the cap the
   agent is told to save what it has computed. A task the agent declares impossible (`AGENT_ERROR`) is not retried, and the
   tasks depending on a failed one are skipped;
4. **draws the charts**: `ChartAgentEngine`. Should it fail, the report has no charts but
   is still written;
5. runs the `ReportAgentEngine` on the results. Should it fail, a plain report is
   rendered from the task summaries and insights, so a run that analysed the data always
   ends with a report;
6. saves the run, report included, and marks the brief `consumed`. The run's
   `analysis_reports` row is also saved after each task and after the charts, so it
   shows the progress.

### Agents

All four engines subclass `SmolagentsEngineBase` (`datachat/smolagents_base.py`), like
the interviewer, and are guarded by `final_answer_checks`.

- **`PlannerAgentEngine`** (`ANALYST_REPORT_MODEL`, `ANALYST_PLAN_MAX_STEPS`): reads the
  brief as compact JSON, sees the whole schema, probes the data with the statistics tools,
  and answers `{"kind":"plan","plan":{...}}`. It keeps the brief's tasks, makes vague
  missions self-contained, adds up to `ANALYST_MAX_EXTRA_TASKS` exploratory tasks
  (anomalies, concentrations, correlations, trend breaks, data quality) grounded in what
  it saw, lists the brief's charts or designs 3–6, and maps metric requests to
  `metrics_config`. Refused until `validate_plan` passes.
- **`TaskAgentEngine`** (`ANALYST_MODEL`, `ANALYST_TASK_MAX_STEPS`): one task. Its
  instructions carry the schema of the plan's relations only, the others named in one
  line (`analyst/sql_prompt.py`), plus the relations above `ANALYST_DATASET_MAX_ROWS`
  with their estimated row counts (`pg_class.reltuples`) and the rules for them: aggregate
  in SQL, sample with `TABLESAMPLE` (the planner gets the same note). Its task carries the brief as context text, its own
  mission and output keys, and a description — not the content — of its inputs and of
  the datasets loaded so far. Never the other missions or the report. Its namespace
  holds `datasets` and `inputs`, placed in `agent.state`. Besides its outputs it records
  notable facts with `record_insight` (text plus computed evidence). Final answer:
  `{"kind":"task_done","summary"}`, refused while a required output is unsaved; or
  `{"kind":"error","message"}`.
- **`ChartAgentEngine`** (`ANALYST_MODEL`, `ANALYST_CHART_MAX_STEPS`): draws every planned
  chart. Its namespace holds `outputs` (every completed task's outputs, full precision)
  and `datasets`; it builds the Chart.js configurations in code, so no number goes
  through the model. Final answer `{"kind":"charts_done","coverage":[{chart, saved,
  reason}]}`, refused until every planned chart is saved (under a name that exists) or
  skipped with a reason.
- **`ReportAgentEngine`** (`ANALYST_REPORT_MODEL`, `ANALYST_REPORT_MAX_STEPS`): reads
  the results and insights and writes the report sections in markdown, placing charts
  and tables by name; insights go to an "additional findings" section. It never queries
  the database and never handles HTML. Final answer: `{"kind":"report_saved"}`, refused
  until the file is written.

### Tools (`analyst/tools/`)

| Agent   | Tools |
| ------- | ----- |
| planner | `sql_stats`, `sql_group_stats`, `sql_correlation`, `sql_outliers`, `sql_engine` |
| task    | `load_dataset` (SELECT → `datasets[name]`, only shape and 3 rows back), `sql_stats`, `sql_group_stats`, `sql_correlation`, `sql_outliers` (computed in the database), `detect_anomalies`, `run_regression`, `run_forecast` (on a loaded dataset, scikit-learn), `save_sub_task_output` (a table above `ANALYST_OUTPUT_MAX_CHARS` becomes `datasets["<task>.<key>"]` plus its first rows; above `ANALYST_DATASET_MAX_ROWS` it is refused), `record_insight`, `sql_engine` (capped at `ANALYST_SQL_MAX_ROWS`) |
| chart   | `save_chart` (a Chart.js configuration), `save_table`, `load_dataset`, `sql_engine` |
| report  | `read_sub_task_state` (outputs as previews, plus insights), `get_sub_task_status`, `save_run_metrics`, `get_delta_section`, `get_all_saved_charts`, `get_html_template`, `save_html_report` |

Every SQL statement a tool builds goes through `sql_guard.validate_select` as the exact
text that runs; names are resolved against the reflected schema and quoted.

### Sandbox

Every analyst agent, and the interviewer (through the engine base's `_executor()` hook),
runs its code in `GuardedPythonExecutor` (`analyst/sandbox.py`):
smolagents' own executor lets code reach a tool's private attributes
(`sql_engine._datasource`), and so query past the SQL guard. pandas
and numpy cannot be imported (only `json`, `math`, `statistics`, `datetime`): agents
compute through the injected DataFrames' methods. Before each snippet runs, its syntax
tree is checked, and file, network and dynamic access is refused: `to_csv`-like
methods, `read_*`, `save*`/`load*`/`dump*`, private attributes, `getattr`, `open`,
`eval`, ... A step the model wrote as an escaped string (literal `\n`, `\"`) is decoded
first when that makes it parse, and so is a `\n` split by a real line break
(`unescape_code`), before the check runs.
The analyst's model calls are cut at 180 s and re-sent up to twice by LiteLLM
(`analyst/model_options.py`, through the engine base's `_model_options()` hook), so a hung
provider call no longer fails a whole agent run. The task text tells the agent to build
outputs from its variables, never from numbers copied out of printed results, and every
analyst agent's task ends with `CODE_STEP_RULE`: each reply is a code step, never a prose
announcement.

### Token economy

- Fresh context per task, no manager LLM.
- Schema scoped to the plan's relations for task and chart agents; large tables named
  with estimated row counts, so they are aggregated or sampled rather than loaded.
- Data in DataFrames, not in the context.
- Outputs capped (`ANALYST_OUTPUT_MAX_CHARS`) and read back by the report agent as
  previews (`ANALYST_PREVIEW_MAX_CHARS`).
- HTML rendered by `report_template.py`, never generated or echoed by the model.
- KPI values filled from the outputs by key (`save_run_metrics`), never relayed by a
  model.
- Charts built in code from the namespace, not from numbers in the prompt.
- A cheaper `ANALYST_MODEL` can run the tasks and charts, and a stronger
  `ANALYST_REPORT_MODEL` the planning and writing.
- Spent on purpose: the planner run and the exploration tasks (`ANALYST_MAX_EXTRA_TASKS`,
  0 turns exploration off).
- Token usage per agent run is recorded in the run's metadata.

### Report and stored run

Each run (`run_id` = `<YYYYmmdd_HHMMSS>_b<brief_id>_<hex>`) is one row of
`analysis_reports`, written through `services/analysis_report_service.py`; nothing is
written to disk:

- `html` — the report, one self-contained page (`analyst/templates/report.html`):
  - KPI cards from the plan's `metrics_config`, with the change since the previous completed run
    of the same brief;
  - the sections, with Chart.js charts (CDN, pinned) and escaped tables;
  - an appendix with any chart or table no section placed;
  - numbers formatted for the report language (`Intl.NumberFormat`).
  - Markdown is rendered with HTML disabled: nothing an agent writes reaches the page
    as raw HTML.
- `metadata` — status, owner, timestamps, metrics (the next run's baseline: the latest
  completed run of the same brief, `previous_report_metadata`), token usage, models,
  `planner` (whether its plan was used, its error message, its last step errors),
  `chart_agent` (done, error, reasons for skipped charts, step errors), `report_agent`
  (fallback report used, error, step errors).
- `plan` — the plan the run followed.
- `state` — every task's status, summary, outputs and `step_errors` (the last 5 step
  errors across attempts, first line each: they may quote SQL, so they stay out of the
  progress events); the insights; the chart and table names.

### Progress and lifecycle

`AnalysisRun` (`analyst/run.py`) holds the status and a numbered event list, read by
`/analysis-status?since=N`. A smolagents step callback emits one `step` event per agent
step, naming the tools the step called. One run per API key lives in `agent_manager`
(kind `analyst`); a finished run is replaced by the next start, and `/end-analysis` (or
replacement) cancels a running one at its next agent step. Runs live in process memory,
like every session, but their rows stay in the database: `/analysis-reports` lists the
caller's runs (without the HTML, optionally for one `brief_id`), `/analysis-report`
returns one whole run as JSON and `/analysis-report-html` its report, all after
`assert_valid_api_key` and only for the caller's own runs.
The report is served with `X-Content-Type-Options: nosniff` and a CSP allowing only its
inline scripts and Chart.js from jsDelivr.

### Usage accounting

Each run binds its `run_id` as the logging request id, and keeps it bound until the
accounting is written. The run records its provider consumption with
`usage.recording.record_run_token_consumption()` — the writer for work outside a
request: it takes the duration explicitly, derives `source` from the user's row and
registers no response-facing row id.

What is written: **one Usage row per `(provider, model)`** the run actually used, with
`service="/analysis-run"` whatever started the run (`/start-analysis` or the
interviewer's approval), `request_id` = the `run_id` and `duration_ms` = the run's own
wall-clock. Tokens are counted per agent label — task labels carry a `task:` prefix so
they cannot collide with the `plan`, `report` and `chart` labels — then folded onto the
model each label runs on (`plan` and `report` on the report model, the rest on the task
model). A model that consumed nothing writes no row.

The call sits in the run's `finally`, so a **failed or cancelled** run is still
accounted for what it consumed. It never raises: a failed user lookup or a failed write
is logged (`analyst_usage_user_lookup_failed`, `analyst_usage_recorded` with
`db_log_ok=false`, `analyst_usage_failed`) and the run's outcome is unchanged. The
per-phase `metadata["tokens"]` saved with the report is application state, not
accounting, and the flat `ANALYST_TOKEN_COST` debit is a third, independent mechanism.

---

## 12. Prompt Management (DB-driven)

Prompt templates can be customized **without redeploying**.

`infrastructure/prompt_utils.load_prompt(title, default_text=...)` resolution order:

1. **Database** — `prompts` table, highest `version` (or a specific version).
2. **In-code default** — the `default_text` argument.
3. **Environment variable** — if `fallback_env_var` is supplied.
4. Empty string.

Known prompt titles used across the codebase:

| Title                                    | Used by                          |
| ---------------------------------------- | -------------------------------- |
| `complete_chat_system`                   | `completion_service`             |
| `compass_agentchat_system`               | `agentchat_service`              |
| `reply_to_prompt_system`                 | `prompt_service`                 |
| `compare_docs_system`                    | `document_comparison_service`    |
| `audio_form_system`, `audio_form_user`   | `audio_form_service`             |
| `describe_image_user`, `vision_ocr_user` | `infrastructure/ai.py`           |
| `data_chat_system`                       | DataChat engine instructions     |
| `start_chat_system`                      | DataChat bootstrap (LLM variant) |
| `data_chat_sql_addendum`                 | DataChat SQL rules, appended to `data_chat_system` when the SQL datasource is enabled |
| `interviewer_system`                     | Interviewer persona, method, output contract, brief standard |
| `interviewer_sql_addendum`               | Interviewer schema + SQL rules, appended to `interviewer_system` |
| `interviewer_turn`                       | Interviewer per-turn task (interview state, latest message, next step) |
| `analyst_plan_system`                    | Analyst planner: turning any brief into a plan, output contract |
| `analyst_plan_turn`                      | Analyst planner: the brief as written |
| `analyst_task_system`                    | Analyst task agent: role, method, insights, output contract |
| `analyst_task_sql_addendum`              | Analyst planner, task and chart agents: the schema + SQL rules |
| `analyst_task_turn`                      | Analyst task agent: brief context, the task, its inputs and datasets |
| `analyst_chart_system`                   | Analyst chart agent: Chart.js rules, coverage contract |
| `analyst_chart_turn`                     | Analyst chart agent: the charts to draw, the outputs and datasets |
| `analyst_report_system`                  | Analyst report agent: role, steps, writing rules, output contract |
| `analyst_report_turn`                    | Analyst report agent: the plan's report requirements and the task summaries |

Manage them via the admin UI (`/admin/prompts`) or the `prompts` table directly.

### Placeholders

`render_prompt(template, **kwargs)` substitutes `{name}` placeholders. Only the keys
passed by the caller are substituted; **every other brace is literal**, so a prompt may
contain JSON examples such as `{"kind":"text"}` without being mangled. A plain
`str.format()` cannot do this — it reads `{"kind":"text"}` as a replacement field and
raises — so when editing a prompt through the admin UI there is no need to double any
braces.

A *placeholder* is defined strictly as a bare identifier in single braces,
`{name}`. `{"kind":"text"}`, `{a.b}`, `{x:>10}` and a lone `{` are therefore not
placeholders and stay literal and silent. A placeholder that **is** recognizable
but was not supplied by the caller — typically a stale name left in a DB-stored
prompt — is left visible in the rendered output and reported as
`event=prompt_placeholder_missing key=<name>`; the other placeholders still
render, so one stale name no longer discards the whole substitution.

| Placeholder    | Available in             |
| -------------- | ------------------------ |
| `{columns}`    | `data_chat_system` — the uploaded dataset's column list |
| `{sql_schema}` | `data_chat_sql_addendum`, `interviewer_sql_addendum`, `analyst_task_sql_addendum` — the rendered database schema |
| `{language}`, `{min_questions}` | `interviewer_system` — the interview language, the minimum questions before a draft |
| `{interview_state}`, `{latest_message}`, `{next_step}` | `interviewer_turn` |
| `{language}` | `analyst_task_system`, `analyst_chart_system`, `analyst_report_system` — the report language |
| `{max_extra}` | `analyst_plan_system` — `ANALYST_MAX_EXTRA_TASKS` |
| `{brief}` | `analyst_plan_turn` — the brief as compact JSON |
| `{max_charts}` | `analyst_chart_system` |
| `{charts}`, `{outputs}`, `{datasets}` | `analyst_chart_turn` |
| `{brief_context}`, `{sub_task}`, `{inputs}`, `{datasets}` | `analyst_task_turn` |
| `{brief_report}`, `{tasks}` | `analyst_report_turn` |

If an override omits `{sql_schema}`, the schema is appended after the template rather
than dropped, so an addendum stored before the placeholder existed keeps working. A
placeholder the caller does not supply is left as literal text and does not prevent the
others from rendering.

---

## 13. Admin Panel

Web UI under `/admin` (Jinja2 templates in `templates/admin/`), protected by
`admin_required` (session-based, bcrypt login at `/admin/login`).

Features:

- **Dashboard** (`/admin`) — user/token stats, CPU/memory (psutil), daily cost,
  recent activity, and a filtered env-var view. Only allowlisted safe values are
  shown; known secrets render as `configured` / `not set`.
- **Users** (`/admin/users`, `/admin/users/<id>/edit`) — paginated, searchable,
  edit token balances.
- **Logs** (`/admin/logs`) — paginated token-usage logs with date range + charts.
- **Feedback** (`/admin/feedback`) — thumbs-up/down review, filter by source/date.
- **Prompts** (`/admin/prompts`, `…/add`, `…/<id>/edit`, `…/<id>/delete`) — full
  CRUD on prompt templates.
- **Costs** (`/admin/costs`, `…/add`, `…/<id>/edit`, `…/<id>/delete`) — per-model
  input/output pricing used to compute `logs.cost`.
- **RAG files** (`/admin/rag-files`, `…/upload`, `…/delete`) — list ingested
  documents, upload new ones into a namespace, and delete a tracked file with its
  namespace chunks.
- **API Docs** (`/admin/api-docs`) — interactive Swagger UI for the HTTP API, rendered
  from [`project_docs/openapi.yaml`](project_docs/openapi.yaml). The spec is served as JSON via
  `/admin/openapi.json`; both routes are behind `admin_required`, and there is an
  "API Docs" entry in the sidebar.

Login uses `ADMIN_USERNAME` + `ADMIN_PASSWORD_HASH` from `AppConfig`.

---

## 14. Adding a New Endpoint (Step-by-Step)

To add, say, `POST /summarize_text`:

1. **Service first.** Add `services/summarize_service.py` with a pure function
   (no Flask imports). Inject the model/provider/api_key as arguments.
2. **(If needed) DB query.** Add a `build_*_query()` in
   `infrastructure/database_methods.py` and a thin wrapper in `database_pg.py`.
3. **Route.** In the appropriate Blueprint (or a new one), add the view function:
   - read `X-API-KEY` / `X-USER-EMAIL`
   - call `assert_valid_api_key(...)`
   - check tokens vs `config.<feature>_token_cost`
   - call the service
   - `log_token_usage(...)` + `edit_tokens(user, -cost)`
   - `return jsonify(...), 200`
4. **Register** any new Blueprint in `main.py`.
5. **Config.** Add new env vars + defaults to `config.py` (`load_config()` and the
   relevant sub-dataclass).
6. **Cost row.** If the endpoint logs usage, make sure a matching row exists in the
   `costs` table for the model+provider, or `log_token_usage()` will raise.
7. **Tests.** Add a test under `tests/` (mock the LLM/DB) and run `pytest`.

---

## 15. Testing

- Framework: **pytest** (`tests/`).
- No shared `conftest.py` or `pytest.ini` — run with defaults:
  ```bash
  pytest
  ```
- Existing tests cover `config.load_config()` (required/optional/defaults), document
  extraction, OCR, the documents route, and AI vision. They mock the DB and LLM
  layers, so **no live Postgres/provider is required**.
- Admin-panel regression coverage includes:
  ```bash
  pytest tests/test_admin_rag_delete.py
  pytest tests/test_admin_dashboard_env.py
  ```
  These verify namespace-aware RAG deletion and dashboard env allowlist/status-only
  behavior.
- **Security regression suite for agent-authored SQL:**
  ```bash
  pytest tests/test_sql_guard.py
  ```
  Runs without a database or mocks. It pins the cases a keyword check cannot catch —
  a write hidden in a CTE, `SELECT ... INTO`, `FOR UPDATE`, a semicolon inside a
  string literal — and doubles as the canary for a sqlglot upgrade that renames an
  expression class. Treat a failure here as a security regression, not a flaky test.
  `tests/test_sql_datasource.py` and `tests/test_sql_tools.py` cover the engine
  options and the tool contracts, also without PostgreSQL.
- **Analysis interviewer:** `tests/test_interviewer_engine.py` (turns, minimum
  interview, approval and refinement; the engine is built through its real
  `__post_init__` with the model, datasource and `CodeAgent` patched),
  `tests/test_interviewer_brief.py` (brief schema and rendering),
  `tests/test_interviewer_routes.py` (HTTP contract), `tests/test_analysis_brief_service.py`
  (storage) and `tests/test_agent_manager.py` (per-kind sessions).
- **Data analyst:** `tests/test_analyst_plan.py` (briefs of many shapes → valid plans,
  `validate_plan`), `tests/test_analyst_orchestrator.py` (planning and its fallback,
  order, retries, skipped dependents, charts, report fallback, cancellation, metadata;
  scripted fake engines),
  `tests/test_analyst_agents.py` (engines built through `__post_init__` as for the
  interviewer), `tests/test_analyst_sql_tools.py`, `tests/test_analyst_sql_prompt.py` and `tests/test_analyst_data_tools.py`
  (tools, on `tests/fake_sql_datasource.py` and small DataFrames),
  `tests/test_analyst_sandbox.py`, `tests/test_analyst_report.py` (metrics, delta,
  rendering), `tests/test_analyst_state.py` and `tests/test_analyst_routes.py`
  (service checks and HTTP contract). Shared builders: `tests/analyst_helpers.py`.
- When writing tests, follow the same pattern: `unittest.mock.patch.dict` for env,
  and mock `infrastructure.*` boundaries. Services are designed to be tested without
  Flask.

> There is no configured lint/typecheck command in the repo. Consider running
> `ruff` / `mypy` locally; if you adopt one, record it in this file or an
> `AGENTS.md` so it is run after edits.

---

## 16. Deployment & CI/CD

### CI (`.github/workflows/build_and_push.yml`)

On every push to any branch **and** on semver tags (`*.*.*`), GitHub Actions:

1. Builds a multi-arch (`linux/amd64`, `linux/arm64`) Docker image.
2. Pushes to **Docker Hub** (`devgnucoop/pandino`) and **GHCR**
   (`ghcr.io/gnucoop/pandino`), tagged with the semver version and `:latest`.
3. Pull requests build but do not push.

Secrets required in GitHub: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`
(`GITHUB_TOKEN` is used for GHCR automatically).

### Production notes

- **Single worker by design.** The default gunicorn command uses `--workers 1`
  because DataChat engines and analysis interviews live in process memory (an
  interview's pending draft included — only approved briefs reach the database). To scale horizontally you must
  add sticky sessions / externalize session state.
- **Persistent volumes:** mount `/tmp/datachat_plots` (or set `DATACHAT_PLOTS_DIR`)
  and the `logs/` directory.
- **Database:** ensure the `pgvector` extension exists, then follow [§5](#5-database-layer).
  On a **new** instance, `init_db` creates the whole schema. On an **existing**
  instance, `init_db` adds only whole missing tables (`CREATE TABLE IF NOT
  EXISTS` never alters a pre-existing table); the eight `add_*_column` commands
  in §5 apply the newer `logs` and `users` columns and must be run as part of
  the upgrade, or writes targeting those columns will fail after deploy.
- **Schema conformance is not verified by the CLI.** The commands above check
  table and column **names** only, so they cannot confirm that a long-lived
  database matches the schema in `init_db()` — types, nullability, defaults,
  constraints and indexes are outside what they inspect, and the repository
  ships no command or test that compares a live schema against the fresh one.
  Treat conformance of an existing instance as **requiring manual verification
  against that database** before relying on it. Two known cases with no
  governed command at all: `feedback.source` and `feedback.log_id` are present
  in the fresh `feedback` table created by `init_db()`, but a `feedback` table
  predating them is not upgraded by anything in the CLI.
- **DataChat SQL datasource:** create a least-privilege role for `DATACHAT_DB_USER`.
  This is the only read-only layer an application bug cannot bypass:
  ```sql
  CREATE ROLE maui_datachat LOGIN PASSWORD '…';
  GRANT CONNECT ON DATABASE analytics TO maui_datachat;
  GRANT USAGE ON SCHEMA public TO maui_datachat;
  GRANT SELECT ON ALL TABLES IN SCHEMA public TO maui_datachat;
  ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT ON TABLES TO maui_datachat;
  ```
  Keep `DATACHAT_SQL_STATEMENT_TIMEOUT_MS` conservative: `psycopg-binary` reaches
  libpq through C and cannot be monkey-patched, so a slow query blocks every greenlet
  in the `-k gevent` worker, not just its own request. Agent-authored SQL makes that
  much easier to trigger than the handwritten queries elsewhere in the codebase.
- **Secrets:** provide all required env vars (see [§4](#4-configuration-system-configpy))
  via your orchestrator's secret store — never bake them into the image.
- **Admin API docs:** `/admin/api-docs` and `/admin/openapi.json` are session-protected;
  keep [`project_docs/openapi.yaml`](project_docs/openapi.yaml) current when endpoint
  contracts change.

---

## 17. Conventions & Style

- **No comments unless necessary** — the codebase is largely comment-light; prefer
  self-documenting names and docstrings (most functions have them).
- **Docstrings** follow Google/NumPy-ish style with `:param:` / `:return:`.
- **SQL safety** — always go through `infrastructure/database_methods.py` builders;
  never f-string SQL.
- **Agent SQL** — every LLM-authored SQL string goes through
  `datachat/sql_guard.validate_select()` before it reaches the database. Never call
  `SqlDatasource.run_select()` directly.
- **Configuration** — prefer `AppConfig` outside bootstrap/config code. If a direct env
  fallback is necessary, keep it explicit, narrow, and documented.
- **Documentation** — use `project_docs/` for versioned project docs. Keep `/docs` for
  local ignored notes and analyses unless the repository policy changes.
- **Prompts** — use `load_prompt(title, default_text=...)` so ops can override
  without a deploy.
- **Token discipline** — every billable route checks balance, debits, and logs.
- **Error responses** — JSON `{"error": "..."}` with an HTTP status; some legacy
  endpoints (`/prompt.txt`, `/storeragfile`) return plain text.
- **Type hints** — widely used (`Response | tuple[Response, int]`, `TypedDict`,
  `dataclass(frozen=True)`); keep new code typed.

---

_If something here drifts from the code, the code is the source of truth._
