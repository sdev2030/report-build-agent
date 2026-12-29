# Report Generation Agent

A local research-and-report pipeline that turns a topic into a grounded,
professional report. Powered by the locally hosted model
(`DeepSeek-V4.1-Flash-1214`, OpenAI-compatible API on `localhost:8888`).

Built with LangChain 1.x + LangGraph 1.x. The pipeline is evidence-first:
research decomposes the topic into queries, the outline emits per-section
retrieval queries, targeted pages are fetched into a verbatim evidence ledger,
and each section writer receives a section-specific evidence packet. A
deterministic claim audit verifies citations, quotes, figures, and coverage;
an optional critic plus a report-level evaluator with bounded revisions
provide quality gates. Per-node reasoning/token budgets and LLM/web response
caches control cost. Finished reports are stored in SQLite, served by a
FastAPI web app, and scored offline by a benchmark harness.

## SOTA design

```
START
  -> research            ReAct web research with query decomposition
  -> plan_outline        validated JSON outline + per-section queries
  -> retrieve_evidence   targeted search/fetch -> section evidence packets
  -> write_section x N   parallel grounded drafting (Send fan-out)
  -> [human_review]      optional interrupt / approve / edit / reject
  -> synthesize_summary  structured full-section digest -> summary
  -> evaluate_report     LLM rubric capped by deterministic claim audit
  -> [revise_sections -> synthesize_summary -> evaluate_report]  bounded loop
  -> compile_report      claim audit + coverage gate + md/html
  -> persist_report      SQLite record + sources/evidence
END
```

Key points:
  Evidence ledger: sources track discovered/partial/retrieved/unavailable plus verbatim fetched text. `verify_claims` requires supporting quotes, rejects invented figures, and counts `[unverified]` markers as declared provenance.
  Retrieval packets: outline queries drive section-specific search/fetch; packets separate evidence-backed sources (cite only these) from discovery-only snippets (mark claims `[unverified]`).
  Quality gates: deterministic claim/evidence audit, optional critic retry, report-level evaluator (LLM score capped by deterministic score), and a bounded revision loop for flagged sections.
  Cost and control: per-node reasoning policy (`LLM_THINKING_NODES`) and token budgets, TTL caches for LLM and web responses, provider fallback, HITL review, queue/auth/CORS, SSRF and path containment, and allowlist HTML sanitization.
  Verification: 191 hermetic tests + CI compile/test workflow; offline quality harness (`python -m report_agent.evaluation --db reports.db`).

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
START -> research -> plan_outline -> retrieve_evidence --fan-out-->
         write_section x N -> [human_review] -> synthesize_summary ->
         evaluate_report --[bounded revise loop]--> compile_report ->
         persist_report -> END
```

| Stage | Purpose |
|---|---|
| **research** | ReAct agent with deterministic query angles, cached web search/fetch, per-run source ledger (`read_state` + verbatim `evidence`) |
| **plan_outline** | Strict JSON outline validated with Pydantic, including per-section retrieval `queries` |
| **retrieve_evidence** | Runs section queries, fetches targeted pages, and builds budgeted evidence packets per section |
| **write_section** | Parallel `Send` fan-out; grounded drafting with inline `[S#]` for Quote-backed sources and `[unverified]` for unsupported claims; optional critic retry |
| **human_review** | Optional interrupt for approve/edit/reject |
| **synthesize_summary** | Structured digest from all sections (full bodies or salient sentences) -> grounded executive summary |
| **evaluate_report** | Report-level rubric score capped by deterministic claim/evidence metrics; flags weak sections |
| **revise_sections** | Rewrites flagged sections from evaluator feedback + evidence packets; bounded rounds |
| **compile_report** | Deterministic claim audit (quotes, figures, coverage gate), md/html rendering, quality/usage footers |
| **persist_report** | Best-effort SQLite persistence including sources/evidence and token usage |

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
tests/                 # 191 hermetic tests: persistence, API, citations, claims/evidence, critic, evaluator, retrieval, caching, evaluation harness, fallback, usage, HITL, security, renderer, config/outline, JSON
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q     # 191 tests, no LLM / network needed
```

Covers `ReportStore` (roundtrip, paging, delete, concurrency, schema incl.
`token_usage`), the API (task lifecycle with a fake worker, validation, 429
queue limit, library CRUD, download fallbacks, token-usage in responses), plus
the SOTA pipeline features: claim-level evidence/quoted-support verification,
section query decomposition and retrieval packets, report evaluator + bounded
revision loop, structured summary digests, per-node thinking/token budgets,
LLM/web caching, and the offline evaluation harness/benchmark rubric (191 tests,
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
(solid-state batteries, quantum computing 2025) require the report to pass the
rubric threshold and all criteria; exit code is 0 only when all benchmark topics
pass.

All 191 tests are hermetic — no LLM or network calls are made. CI runs the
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
