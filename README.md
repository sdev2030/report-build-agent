# Report Generation Agent

An intelligent agent that **researches any topic, plans an outline, writes
detailed sections *in parallel*, and compiles a professional report** —
powered by the locally hosted model (`DeepSeek-V4.1-Flash-1214` via
tensorfold-dsv41, OpenAI-compatible API on `localhost:8888`).

Built with **LangChain 1.x + LangGraph 1.x**: the research stage is a
**ReAct agent** (LLM + web tools in a think→act→observe loop) inside a typed
LangGraph pipeline, and sections are written **concurrently** via LangGraph
`Send` fan-out. A **per-section critic** optionally scores and rewrites each
draft before final compilation. A **citation validator** checks that every
`[S#]` marker resolves to a registered source. An optional
**human-in-the-loop review** pause lets you inspect and edit sections before
the summary and final report are produced. A **multi-provider fallback**
tries a secondary LLM endpoint when the primary is unreachable. **Token
cost accounting** tracks cumulative LLM usage across all pipeline stages.
Finished reports are stored in **SQLite** and served by a **FastAPI** web app.
See **[plan.md](plan.md)** for the full design.

## Quickstart (CLI)

```bash
cd report-build-agent
.venv/bin/python -m report_agent "Solid-state battery technology and commercialization"
```

Progress streams to the console (each ReAct tool call is shown live).
The report is written to `reports/<timestamp>-<slug>.md` (+ `.html`) **and**
inserted into `reports.db` (SQLite).

Useful flags:

```bash
.venv/bin/python -m report_agent "your topic" \
    --sections 5        # target 3-8 sections
    --out reports/      # output directory
    --model <id>        # different model served at the endpoint
    --base-url <url>    # different OpenAI-compatible endpoint
    --max-steps 24      # recursion limit for the ReAct research agent
    --no-html           # markdown only
    --interactive       # pause after drafting for human review before compile
    --quiet             # no progress output
```

With `--interactive` the pipeline pauses after all sections are written and
prompts you on the terminal to **approve**, **edit** a section, or **cancel**.
When enabled, cumulative token usage is printed at the end of the run.

## Web app (API + UI)

```bash
.venv/bin/python app.py          # or: .venv/bin/uvicorn app:app --port 8000
# → http://127.0.0.1:8000        (UI: /)      API docs: /docs
```

| Endpoint | Description |
|---|---|
| `GET /` | Web UI (submit a topic, watch progress, browse the library) |
| `GET /api/health` | Service + model readiness probe (`llm_reachable`, `model_served`), queue depth |
| `POST /api/reports` | Start a report → `202 {task_id}` (body: `topic`, optional `sections` 3–8, `out_dir`, `interactive`) |
| `GET /api/tasks/{task_id}` | Task lifecycle: `queued/running/awaiting_review/completed/failed`, phase, `sections_done/total`, log tail, `report_id`, `token_usage` |
| `POST /api/tasks/{task_id}/review` | Queue resume of an `awaiting_review` task in the worker pool: `{"action": "approve"|"edit"|"reject", "feedback": "...", "sections": [{"index":0,"body":"..."}]}`; poll `GET /api/tasks/{task_id}` for completion/rejection |
| `GET /api/reports` | Persisted library (newest first, `?limit=&offset=`) |
| `GET /api/reports/{id}` | Full report: markdown, html, outline, sections, sources, errors, `token_usage` |
| `GET /api/reports/{id}/download?format=md\|html` | Download (file on disk, DB copy as fallback) |
| `DELETE /api/reports/{id}` | Remove row + generated files |

Concurrent runs are capped by `REPORT_MAX_CONCURRENT_RUNS` (default 2);
further submissions queue up to `REPORT_MAX_QUEUED_RUNS` (default 8) and
then get `429`. Review resumes also acquire the concurrency semaphore in the
worker pool. Completed/failed/awaiting-review tasks and their in-memory graphs
are pruned after `REPORT_TASK_TTL_SECONDS` (default 3600) and completed/failed
tasks are capped by `REPORT_MAX_STORED_TASKS`. Each run builds its own
`Settings`, graph and `SourceRegistry`, so parallel runs never share mutable state.

API hardening: `REPORT_API_TOKEN` optionally requires `Authorization: Bearer
<token>` or `X-API-Token` on `/api` data endpoints; `REPORT_CORS_ORIGINS`
accepts a comma-separated allowlist (empty disables cross-origin access).
Request `out_dir` values are constrained under `REPORT_OUT_DIR`, downloads and
deletes only touch files inside that root, and generated HTML is allowlist
sanitized against raw HTML/JS injection. `web_fetch` blocks SSRF targets,
revalidates redirects, caps response bytes (`WEB_FETCH_MAX_BYTES`), and fetched
content is treated as untrusted input.

## Docker

```bash
docker compose up --build -d
# UI/API on :8000; LLM reached at host.docker.internal:8888 (host-gateway)
# generated reports + reports.db persisted under ./reports
```

## How it works

```
START ─► research ─► plan_outline ═(Send fan-out)═► write_section × N (parallel)
        ─► [human_review] ─► synthesize_summary ─► compile_report ─► persist_report ─► END
```

(`human_review` is only in the graph when `interactive=True`; otherwise
`write_section` flows directly to `synthesize_summary`.)

| Stage | What happens |
|---|---|
| **research** | ReAct sub-agent: `web_search` (ddgs) + `web_fetch` (requests + lxml), per-run `SourceRegistry` with stable `[S#]` ids, structured brief; token usage tracked |
| **plan_outline** | LLM → strict JSON outline (title, sections, objectives, key points); robust JSON parsing + deterministic fallback |
| **write_section** | **One parallel LLM call per section** (LangGraph `Send`), 350–600 words, inline `[S#]` citations; optional **critic** pass scores the draft and rewrites once if below threshold; order restored at render time |
| **human_review** *(interactive)* | `interrupt()` pauses the graph; CLI or API caller approves, edits sections, or rejects |
| **synthesize_summary** | 150–250 word executive summary distilled from the finished sections |
| **compile_report** | Deterministic assembly: title, metadata, summary, TOC, sections, references, **citation audit**, data-quality notes, token-usage footer → `.md` + `.html` |
| **persist_report** | Best-effort `INSERT` into SQLite (`ReportStore`); failures are recorded, never fatal; stores `token_usage` |

## Module layout

```
report_agent/
├── config.py          # Settings (env/.env driven, incl. db_path / concurrency / critic / fallback)
├── llm.py             # ChatOpenAI factory + get_llm_with_fallback (multi-provider failover)
├── state.py           # ReportState (ordered sections, usage reducer, review_feedback)
├── prompts.py         # every prompt template (incl. critic system + prompt)
├── json_utils.py      # robust JSON extraction from LLM output
├── citations.py       # SourceRegistry + validate_citations (deterministic [S#] check)
├── tools/research.py  # web_search / web_fetch + make_research_tools(registry, settings)
├── nodes.py           # pipeline nodes incl. human_review, critic retry, usage tracking, persistence
├── graph.py           # build_report_graph(): Send fan-out + optional human_review + persistence
├── report.py          # markdown/html rendering, ordering, file writing, token-usage footer
├── persistence.py     # ReportStore — thread-safe SQLite wrapper (WAL, token_usage column)
├── cli.py             # argparse entry point (--interactive, token-usage print)
└── __main__.py        # python -m report_agent
app.py                 # FastAPI server (create_app factory, background workers, /review endpoint)
index.html             # single-page web UI (no external dependencies)
schema.sql             # reports table (applied idempotently on first use)
tests/                 # 131 hermetic tests: persistence, API, citations, critic, fallback, usage, HITL, research/tools, security, renderer, config/outline, JSON
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q     # 131 tests, no LLM / network needed
```

Covers `ReportStore` (roundtrip, paging, delete, concurrency, schema incl.
`token_usage`), the API (task lifecycle with a fake worker, validation, 429
queue limit, library CRUD, download fallbacks, token-usage in responses), plus
the v0.3.0 pipeline-quality features: citation validation, critic retry logic,
LLM multi-provider fallback, the `usage` reducer, and HITL (graph structure,
`human_review_node` decisions, `_merge_sections` resume semantics).

All 131 tests are hermetic — no LLM or network calls are made. CI runs the
suite plus a compile check via `.github/workflows/ci.yml`.

## Environment

All knobs (endpoint, model, token budgets, section counts, timeouts,
`REPORT_DB_PATH`, `REPORT_MAX_CONCURRENT_RUNS`, `REPORT_MAX_QUEUED_RUNS`,
`REPORT_TASK_TTL_SECONDS`, `REPORT_MAX_STORED_TASKS`, `REPORT_API_TOKEN`,
`REPORT_CORS_ORIGINS`, critic settings, fallback endpoint, `SECTION_WORD_MIN` /
`SECTION_WORD_MAX`, `SUMMARY_DIGEST_CHAR_BUDGET`, `HEALTH_PROBE_TIMEOUT_S`,
`REPORT_INTERACTIVE_REVIEW`, …) can be set via `.env` —
start from [`.env.example`](.env.example). Python 3.10+, packages in
[`requirements.txt`](requirements.txt). A reachable local model endpoint and
outbound web access for research (the agent degrades gracefully and notes
gaps if the web is unavailable).
