# Report Generation Agent

An intelligent agent that **researches any topic, plans an outline, writes
detailed sections *in parallel*, and compiles a professional report** —
powered by the locally hosted model (`DeepSeek-V4.1-Flash-1214` via
tensorfold-dsv41, OpenAI-compatible API on `localhost:8888`).

Built with **LangChain 1.x + LangGraph 1.x**: the research stage is a
**ReAct agent** (LLM + web tools in a think→act→observe loop) inside a typed
LangGraph pipeline, and sections are written **concurrently** via LangGraph
`Send` fan-out. A **per-section critic** optionally scores and rewrites each
draft before final compilation. A **claim-level evidence ledger** captures
fetched page text, checks verbatim supporting quotes, and gates citation
coverage (`verify_claims`). An outline-level **query decomposition** drives
per-section retrieval packets, and a **report-level evaluator** scores the
assembled report and runs a bounded section-revision loop. The executive
summary synthesises a structured full-section digest. Optional
**human-in-the-loop review** pauses for inspection/editing; a **multi-provider
fallback** retries a secondary endpoint; and a **per-node reasoning/token
budget + LLM/web response cache** controls cost. Finished reports are stored
in **SQLite**, served by a **FastAPI** web app, and can be scored offline with
the `report_agent.evaluation` quality harness. See **[plan.md](plan.md)** for
the full design.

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
START ─► research ─► plan_outline ─► retrieve_evidence ═(Send fan-out)═► write_section × N
        ─► [human_review] ─► synthesize_summary ─► evaluate_report ─► [revise_sections ↻ summary]
        ─► compile_report ─► persist_report ─► END
```

(`human_review` is only in the graph when `interactive=True`; `revise_sections`
loops back to `synthesize_summary` at most `EVALUATOR_MAX_REVISION_ROUNDS` times
when the evaluator flags sections below `EVALUATOR_MIN_SCORE`.)

| Stage | What happens |
|---|---|
| **research** | ReAct sub-agent with deterministic query decomposition (overview, latest developments, data, risks, outlook) + `web_search` (ddgs, cached raw results) + `web_fetch` (requests + lxml, SSRF-safe, cached); per-run `SourceRegistry` tracks stable `[S#]` ids, `read_state` (`discovered/partial/retrieved/unavailable`), snippet and verbatim fetched `evidence` |
| **plan_outline** | LLM → strict JSON outline (title, sections, objectives, key points, per-section retrieval `queries`); robust JSON parsing/validation + deterministic fallback; retries include validation feedback |
| **retrieve_evidence** | Runs outline-derived section queries, fetches up to `SECTION_RETRIEVAL_FETCH_TOP` new sources per section, updates the evidence ledger, and builds a budgeted section-specific evidence packet (relevant sources + verbatim quotes + brief extracts) |
| **write_section** | **One parallel LLM call per section** (LangGraph `Send`) using its evidence packet; inline `[S#]` citations, `[unverified]` for unsupported claims; optional **critic** pass scores and rewrites once if below threshold; order restored at render time |
| **human_review** *(interactive)* | `interrupt()` pauses the graph; CLI or API caller approves, edits sections, or rejects |
| **synthesize_summary** | Structured full-section digest (full bodies when budget permits, else salient sentences ranked by citations/numbers/keywords across the entire body) → grounded 150–250 word executive summary; deterministic fallback covers all sections |
| **evaluate_report** | Report-level rubric evaluator (LLM score capped by deterministic claim/evidence metrics) flags sections for bounded revision; falls back to deterministic scoring on LLM failure/invalid JSON |
| **revise_sections** *(bounded)* | Rewrites flagged sections with evaluator feedback + evidence packet; rejects revisions outside word budget or with orphan citations; increments `revision_rounds` |
| **compile_report** | Deterministic assembly with **claim-level grounding audit** (`verify_claims`: orphan/missing markers, cited sources without fetched evidence, claims lacking verbatim quotes, citation coverage gate), data-quality notes, token usage and quality evaluation footer → `.md` + `.html` |
| **persist_report** | Best-effort `INSERT` into SQLite (`ReportStore`); failures recorded, never fatal; stores `token_usage` and sources/evidence |

## Module layout

```
report_agent/
├── config.py          # Settings (env/.env driven: budgets, critic/evaluator, retrieval packets, caches)
├── cache.py           # thread-safe TTL/LRU response cache (LLM + web)
├── llm.py             # ChatOpenAI factory + fallback + per-node thinking policy + cache wrapper
├── state.py           # ReportState (ordered sections, packets, evaluation, usage reducer, review flags)
├── prompts.py         # prompt templates (research/outline/section/critic/evaluator/reviser/summary)
├── json_utils.py      # robust JSON extraction from LLM output
├── citations.py       # SourceRegistry (read_state/evidence), validate_citations, verify_claims, quote selection
├── tools/research.py  # cached web_search/web_fetch + SSRF checks + evidence recording
├── nodes.py           # research/outline/retrieval/write/critic/review/evaluate/revise/summary/compile/persist
├── graph.py           # build_report_graph(): retrieval, Send fan-out, bounded evaluator loop, persistence
├── report.py          # markdown/html rendering, ordering, file writing, usage/evaluation footer
├── evaluation.py      # offline quality harness: rubric metrics + benchmark topics (CLI)
├── persistence.py     # ReportStore — thread-safe SQLite wrapper (WAL, token_usage column)
├── cli.py             # argparse entry point (--interactive, token-usage print)
└── __main__.py        # python -m report_agent
app.py                 # FastAPI server (create_app factory, background workers, /review endpoint)
index.html             # single-page web UI (no external dependencies)
schema.sql             # reports table (applied idempotently on first use)
tests/                 # 186 hermetic tests: persistence, API, citations, claims/evidence, critic, evaluator, retrieval, caching, evaluation harness, fallback, usage, HITL, security, renderer, config/outline, JSON
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q     # 186 tests, no LLM / network needed
```

Covers `ReportStore` (roundtrip, paging, delete, concurrency, schema incl.
`token_usage`), the API (task lifecycle with a fake worker, validation, 429
queue limit, library CRUD, download fallbacks, token-usage in responses), plus
the SOTA pipeline features: claim-level evidence/quoted-support verification,
section query decomposition and retrieval packets, report evaluator + bounded
revision loop, structured summary digests, per-node thinking/token budgets,
LLM/web caching, and the offline evaluation harness/benchmark rubric (186 tests,
hermetic — no LLM or network calls). CI runs the suite plus a compile check via
`.github/workflows/ci.yml`.

## Quality evaluation harness

```bash
.venv/bin/python -m report_agent.evaluation --db reports.db
.venv/bin/python -m report_agent.evaluation --db reports.db --compact
```

Scores every saved report offline against deterministic rubric metrics:
citation/evidence coverage, supported-claim ratio, section-count compliance,
word-budget compliance, heading duplication, source diversity, topic keyword
coverage, diagnostics and persisted evaluator score. Benchmark topics
(solid-state batteries, quantum computing 2025, fusion energy) require the
report to pass the rubric threshold and all criteria; exit code is 0 only when
all benchmark topics pass.

All 186 tests are hermetic — no LLM or network calls are made. CI runs the
suite plus a compile check via `.github/workflows/ci.yml`.

## Environment

All knobs (endpoint, model, token budgets, section counts, timeouts,
`REPORT_DB_PATH`, `REPORT_MAX_CONCURRENT_RUNS`, `REPORT_MAX_QUEUED_RUNS`,
`REPORT_TASK_TTL_SECONDS`, `REPORT_MAX_STORED_TASKS`, `REPORT_API_TOKEN`,
`REPORT_CORS_ORIGINS`, critic/evaluator settings, claim audit thresholds
(`REPORT_ENABLE_CLAIM_AUDIT`, `CITATION_MIN_COVERAGE`, `EVIDENCE_MIN_OVERLAP`,
`REQUIRE_SOURCE_EVIDENCE`), retrieval packet settings
(`SECTION_RETRIEVAL_ENABLED`, `SECTION_RETRIEVAL_QUERIES`,
`SECTION_RETRIEVAL_FETCH_TOP`, `SECTION_PACKET_CHAR_BUDGET`,
`SECTION_PACKET_SOURCE_LIMIT`), per-node thinking/token budgets
(`LLM_THINKING_NODES`, `RESEARCH_MAX_TOKENS`, `SUMMARY_MAX_TOKENS`,
`REVISE_MAX_TOKENS`), caches (`LLM_CACHE_ENABLED`, `WEB_CACHE_ENABLED`, TTL/max
entries), fallback endpoint, `SECTION_WORD_MIN` / `SECTION_WORD_MAX`,
`SUMMARY_DIGEST_CHAR_BUDGET`, `HEALTH_PROBE_TIMEOUT_S`,
`REPORT_INTERACTIVE_REVIEW`, …) can be set via `.env` —
start from [`.env.example`](.env.example). Python 3.10+, packages in
[`requirements.txt`](requirements.txt). A reachable local model endpoint and
outbound web access for research (the agent degrades gracefully and notes
gaps if the web is unavailable).
