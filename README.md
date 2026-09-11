# Report Generation Agent

An intelligent agent that **researches any topic, plans an outline, writes
detailed sections *in parallel*, and compiles a professional report** —
powered by the locally hosted model (`RadixArk/Qwen3.8-27B-NVFP4` via
SGLang, OpenAI-compatible API on `localhost:30000`).

Built with **LangChain 1.x + LangGraph 1.x**: the research stage is a
**ReAct agent** (LLM + web tools in a think→act→observe loop) inside a typed
LangGraph pipeline, and sections are written **concurrently** via LangGraph
`Send` fan-out. Finished reports are stored in **SQLite** and served by a
**FastAPI** web app. See **[plan.md](plan.md)** for the full design.

## Quickstart (CLI)

```bash
cd 1-build-agent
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
    --quiet             # no progress output
```

## Web app (API + UI)

```bash
.venv/bin/python app.py          # or: .venv/bin/uvicorn app:app --port 8000
# → http://127.0.0.1:8000        (UI: /)      API docs: /docs
```

| Endpoint | Description |
|---|---|
| `GET /` | Web UI (submit a topic, watch progress, browse the library) |
| `GET /api/health` | Service/model status, queue depth |
| `POST /api/reports` | Start a report → `202 {task_id}` (body: `topic`, optional `sections` 3–8, `out_dir`) |
| `GET /api/tasks/{task_id}` | Task lifecycle: `queued/running/completed/failed`, phase, `sections_done/total`, log tail, `report_id` |
| `GET /api/reports` | Persisted library (newest first, `?limit=&offset=`) |
| `GET /api/reports/{id}` | Full report: markdown, html, outline, sections, sources, errors |
| `GET /api/reports/{id}/download?format=md\|html` | Download (file on disk, DB copy as fallback) |
| `DELETE /api/reports/{id}` | Remove row + generated files |

Concurrent runs are capped by `REPORT_MAX_CONCURRENT_RUNS` (default 2);
further submissions queue up to `REPORT_MAX_QUEUED_RUNS` (default 8) and
then get `429`. Each run builds its own `Settings`, graph and `SourceRegistry`,
so parallel runs never share mutable state.

## Docker

```bash
docker compose up --build -d
# UI/API on :8000; LLM reached at host.docker.internal:30000 (host-gateway)
# reports/ + reports.db persisted in ./reports
```

## How it works

```
START ─► research ─► plan_outline ═(Send fan-out)═► write_section × N (parallel)
                                    synthesize_summary ─► compile_report ─► persist_report ─► END
```

| Stage | What happens |
|---|---|
| **research** | ReAct sub-agent: `web_search` (ddgs) + `web_fetch` (requests + lxml), per-run `SourceRegistry` with stable `[S#]` ids, structured brief |
| **plan_outline** | LLM → strict JSON outline (title, sections, objectives, key points); robust JSON parsing + deterministic fallback |
| **write_section** | **One parallel LLM call per section** (LangGraph `Send`), 350–600 words, inline `[S#]` citations; order restored at render time |
| **synthesize_summary** | 150–250 word executive summary distilled from the finished sections |
| **compile_report** | Deterministic assembly: title, metadata, summary, TOC, sections, references, data-quality notes → `.md` + `.html` |
| **persist_report** | Best-effort `INSERT` into SQLite (`ReportStore`); failures are recorded, never fatal |

## Module layout

```
report_agent/
├── config.py          # Settings (env/.env driven, incl. db_path / concurrency)
├── llm.py             # ChatOpenAI factory for the local SGLang endpoint
├── state.py           # ReportState (ordered sections list + append-only reducers)
├── prompts.py         # every prompt template
├── json_utils.py      # robust JSON extraction from LLM output
├── citations.py       # SourceRegistry — dedup + stable [S#] ids (per-run)
├── tools/research.py  # web_search / web_fetch + make_research_tools(registry, settings)
├── nodes.py           # pipeline nodes incl. persist_report_node
├── graph.py           # build_report_graph(): Send fan-out + persistence wiring
├── report.py          # markdown/html rendering, ordering, file writing
├── persistence.py     # ReportStore — thread-safe SQLite wrapper (WAL)
├── cli.py             # argparse entry point
└── __main__.py        # python -m report_agent
app.py                 # FastAPI server (create_app factory, background workers)
index.html             # single-page web UI (no external dependencies)
schema.sql             # reports table (applied idempotently on first use)
tests/                 # pytest suite (persistence + API, hermetic)
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q     # 27 tests, no LLM / network needed
```

Covers `ReportStore` (roundtrip, paging, delete, concurrency, schema) and the
API (task lifecycle with a fake worker, validation, 429 queue limit, library
CRUD, download fallbacks).

## Environment

All knobs (endpoint, model, token budgets, section counts, timeouts,
`REPORT_DB_PATH`, `REPORT_MAX_CONCURRENT_RUNS`, …) can be set via `.env` —
start from [`.env.example`](.env.example). Python 3.10+, packages in
[`requirements.txt`](requirements.txt). A reachable SGLang endpoint and
outbound web access for research (the agent degrades gracefully and notes
gaps if the web is unavailable).
