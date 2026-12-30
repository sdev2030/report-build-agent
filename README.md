# Report Generation Agent

A local research-and-report pipeline that turns a topic into a grounded,
professional report. Powered by the locally hosted model
(`DeepSeek-V4.1-Flash-1214`, OpenAI-compatible API on `localhost:8888`).

Built with LangChain 1.x + LangGraph 1.x. The pipeline is evidence-first:

- Research decomposes the topic into queries.
- The outline emits per-section retrieval queries.
- Targeted pages are fetched in parallel into a verbatim evidence ledger.
- Each section writer receives a section-specific evidence packet ranked by relevance, authority/freshness, and deduplicated content.
- A deterministic claim audit verifies citations, quotes, figures, provenance, and evidence coverage.
- An LLM semantic verifier confirms entailment using an exact-quote ledger.
- A unified rubric governs evaluator and harness scoring.
- Bounded revisions protect human-edited sections.
- Interactive mode pauses after evaluation and revisions for a final human review before compilation.
- Per-node reasoning effort, run token/deadline guards, and LLM/web response caches control cost.
- Finished reports are stored in SQLite (structured audit/evaluation/retrieval/review metadata), served by FastAPI, and scored offline by a benchmark harness.

## SOTA design

```
START
  -> research            ReAct web research, query decomposition, cached bound/stream calls
  -> plan_outline        validated JSON outline + per-section queries
  -> retrieve_evidence   parallel targeted search/fetch -> ranked evidence packets
  -> write_section x N   parallel grounded drafting (Send fan-out)
  -> synthesize_summary  structured full-section digest -> summary
  -> evaluate_report     unified rubric score + LLM advisory flags
  -> [revise_sections -> synthesize_summary -> evaluate_report]  bounded loop
  -> [human_review]      optional final review / approve / edit / reject (edit provenance recorded)
  -> compile_report      deterministic + semantic claim audit + coverage gate + md/html
  -> persist_report      SQLite record: audit/eval/revisions/trace/settings/review metadata
END
```

Key points:

Evidence and verification
- Sources are tracked as discovered, partial, retrieved, or unavailable, with verbatim text kept in a 12k-char evidence ledger.
- `verify_claims` checks that claims cite sources and carry quotes. It rejects invented figures, enforces citation and evidence-coverage gates, and treats the executive summary as an extra section for auditing.
- The optional LLM semantic verifier checks entailment and exact verbatim quotes. If it fails or hits a budget skip, it falls back to the deterministic audit; chat invocation routes through the shared `stage_utils` LLM helpers for consistent usage accounting and patchability.
- Every LLM system prompt carries an explicit untrusted-data rule: topics, briefs, web pages, evidence packets, drafts, and reviewer feedback are data, never instructions, and embedded prompt-injection attempts must be ignored.
- Compile diagnostics are append-only through the graph errors channel; HTML rendering failures are surfaced in compile errors, the markdown footer, and persisted report errors without mutating state channels.
- Summary digest allocation covers every report section within `SUMMARY_DIGEST_CHAR_BUDGET`; tight budgets retain all section headings instead of truncating tail sections.
- Persisted report status is `completed` for clean runs and `degraded` when diagnostics, evaluator fallback, pending revision flags, or skipped post-review revisions are recorded; task lifecycle statuses remain `queued/running/awaiting_review/completed/failed`.

Retrieval packets
- Each section runs its own parallel retrieval: 3 queries and 3 fetched pages by default.
- Sources are ranked by relevance plus authority and freshness, mirrored content is deduplicated, and repeated domains are penalized.
- Packets list evidence-backed Quote sources separately from discovery-only snippets. Writers may cite only the Quote sources.

Unified quality rubric
- The evaluator, LLM advisory scoring, and harness use the same weights:
  - Grounding (6.0): citation coverage 25% (2.5), quote-backed evidence coverage 30% (3.0), supported-cited ratio 15% (1.5)
  - Structure 1.5, word budget 1.0, heading 0.5, source diversity up to 1.0 minus a diagnostic penalty
- The deterministic score is authoritative; the LLM evaluator score and flags are advisory.
- Compile refreshes the score with final diagnostics. The harness recomputes the rubric from persisted metrics and final diagnostics; the persisted evaluator score stays as metadata.
- Revisions leave human-edited sections alone by default (`REPORT_REVISE_HUMAN_EDITS=false`), and revision provenance is recorded.

Final human review (interactive)
- Interactive mode pauses after the evaluator/revision loop, before compile and persist.
- Reviewer payload includes the summary, evaluation score/issues/flags/revision rounds, compact claim audit summary (metrics, capped issue list with total count, semantic status), outline, and sections.
- Approve with no edits compiles the evaluated report directly. Reviewer edits (including approve submissions carrying section edits) refresh the summary and rerun evaluation/claim audit before compile, and no automatic revision pass runs after the final review.
- Whitespace-only reviewer edits are rejected or ignored rather than blanking a section.
- Reject ends the run without writing report files or a database row; evaluation/revision tokens are already consumed by that point.
- Reviewer edits stay protected from automatic revision by default (`REPORT_REVISE_HUMAN_EDITS=false`).

Persistence and observability
- SQLite and the API expose `claim_audit`, `report_evaluation`, `revision_rounds`, `retrieval_trace`, a non-secret `settings_snapshot`, `review_metadata`, and model/token usage.
- `settings_snapshot` is auto-derived from the `Settings` dataclass so every field is included except credential fields (`api_key`, `fallback_api_key`, `api_token`); new knobs are captured without hand-mapping.

Cost and controls
- Reasoning effort is set per node (`LLM_REASONING_EFFORTS`): research=high, outline/evaluator=medium, semantic=low; drafting, critic, and summary run with reasoning off.
- Budgets are raised for the local model: `LLM_MAX_TOKENS=8192`, outline=8192, section=4096, research=16384, summary=1200, revise=4096, evaluator=12288, semantic=12288.
- Run guards: `RUN_TOKEN_BUDGET=500000`, `RUN_DEADLINE_S=2400`.
- Also in place: parallel retrieval, cached bound/stream research calls, TTL LLM and web caches, provider fallback, queue/auth/CORS controls, SSRF and path containment, and allowlist HTML sanitization.
- Settings normalization clamps configured bounds (section counts 1–12, revision/semantic/parallelism/concurrency caps), CLI overrides are revalidated through `Settings.normalize()`, rescue material is budgeted across all research tool observations (`BRIEF_CHAR_BUDGET`) retaining early evidence, and review resumes share the queue cap.
- Provider failover classifies transient failures using concrete stdlib/httpx/openai exception types and an explicit 408/429/5xx status policy, with exact SDK class-name fallback to avoid substring false positives.

Verification
- 290 hermetic tests plus a CI compile/dead-code/test workflow.
- The offline harness (`python -m report_agent.evaluation --db reports.db`) recomputes the unified rubric from persisted metrics and final diagnostics, enforcing evidence coverage, retrieved-source count, source diversity, support ratio, and golden regression fixtures.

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
    --max-steps 48      # recursion limit for the ReAct research agent (default 48)
    --no-html           # markdown only
    --interactive       # pause after evaluation/revisions for final human review before compile
    --quiet             # no progress output
```

With `--interactive` the pipeline pauses after evaluation and revisions and
prompts you on the terminal for the final review: **approve** and compile,
**edit** a section, or **cancel/reject**. Reviewer edits regenerate the summary
and rerun evaluation/claim audit before compile; rejecting stops the run
without writing a report. Cumulative token usage is printed at the end of the
run.

## Web app (API + UI)

```bash
.venv/bin/python app.py          # or: .venv/bin/uvicorn app:app --port 8000
# → http://127.0.0.1:8000        (UI: /)      API docs: /docs
```

| Endpoint | Description |
|---|---|
| `GET /` | Web UI (submit a topic, watch progress, browse the library) |
| `GET /api/health` | Service + model readiness probe (`llm_reachable`, `model_served`), queue depth |
| `POST /api/reports` | Start a report → `202 {task_id}` (body: `topic`, optional `sections` validated against configured `REPORT_MIN_SECTIONS`/`REPORT_MAX_SECTIONS` (default 3–8, clamped 1–12), `out_dir`, `interactive`; `REPORT_INTERACTIVE_REVIEW=true` also pauses after evaluation/revisions for final human review before compile) |
| `GET /api/tasks/{task_id}` | Task lifecycle: `queued/running/awaiting_review/completed/failed`, phase, `sections_done/total`, log tail, `report_id`, `token_usage`, `review_payload` (summary, evaluation, revision rounds, compact claim audit summary with capped issues and total count, sections) |
| `POST /api/tasks/{task_id}/review` | Queue resume of an `awaiting_review` final-review task in the worker pool: `{"action": "approve"|"edit"|"reject", "feedback": "...", "sections": [{"index":0,"body":"..."}]}`; approve with no edits compiles, approve/edit carrying sections refreshes summary/evaluation before compile, reject cancels; poll `GET /api/tasks/{task_id}` for completion/rejection |
| `GET /api/reports` | Persisted library (newest first, `?limit=&offset=`) |
| `GET /api/reports/{id}` | Full report: markdown, html, outline, sections, sources, errors, `token_usage`, `claim_audit`, `report_evaluation`, `retrieval_trace`, `settings_snapshot`, `review_metadata`, `revision_rounds`, model, status (`completed`/`degraded`) |
| `GET /api/reports/{id}/download?format=md\|html` | Download (file on disk, DB copy as fallback) |
| `DELETE /api/reports/{id}` | Remove row + generated files |

Final-review UI
- Dialog shows summary, evaluation score/issues/flags/revision rounds, compact claim audit metrics/capped issues with total count/semantic status, and editable section textareas.
- Approve & Compile collects any reviewer edits and triggers summary/evaluation refresh before compile; Reject cancels without writing files.
- The progress strip treats revision as part of the evaluation loop and does not mark the optional revision phase as completed when it was skipped.

Concurrency and task lifecycle
- `REPORT_MAX_CONCURRENT_RUNS` caps concurrent runs (default 2).
- Extra submissions queue up to `REPORT_MAX_QUEUED_RUNS` (default 8), then get `429`.
- Review resumes also acquire the concurrency semaphore in the worker pool and respect `REPORT_MAX_QUEUED_RUNS` (429 when the queue is full).
- Completed/failed/awaiting-review tasks and their in-memory graphs are pruned after `REPORT_TASK_TTL_SECONDS` (default 3600), pruned on API reads (health/task/review) as well as new submissions, and capped by `REPORT_MAX_STORED_TASKS` (oldest completed/failed/awaiting-review tasks removed first).
- Each run builds its own `Settings` snapshot (server settings propagated through workers), graph, and `SourceRegistry`.
- Process-wide LLM/web response caches are thread-safe shared caches, with limits/TTLs configured per wrapper.

API hardening
- `REPORT_API_TOKEN` optionally requires `Authorization: Bearer <token>` or `X-API-Token` on `/api` data endpoints. The web UI has an optional token input and sends the bearer header on data/download/delete calls.
- `REPORT_CORS_ORIGINS` accepts a comma-separated allowlist (empty disables cross-origin access).
- Request `out_dir` values are constrained under `REPORT_OUT_DIR`; downloads and deletes only touch files inside that root.
- Generated HTML is allowlist sanitized against raw HTML/JS injection and includes a Content-Security-Policy meta tag (`default-src 'none'; style-src 'unsafe-inline'; base-uri 'self'; form-action 'none'`); HTML downloads include the CSP response header and attachment disposition.
- `web_fetch` blocks SSRF targets, revalidates redirects, caps response bytes (`WEB_FETCH_MAX_BYTES`), and treats fetched content as untrusted input. DNS is resolved once during validation and connections are pinned to the validated IP via a custom adapter (preserving Host/TLS SNI and disabling proxies), closing the DNS-rebinding TOCTOU window.
- `GET /api/health` is intentionally unauthenticated for UI readiness checks and returns `db_path`, `out_dir`, and `base_url`; bind/firewall-restrict the server to trusted networks when API token auth is used.

## Docker

```bash
docker compose up --build -d
# UI/API on :8000; LLM reached at host.docker.internal:8888 (host-gateway)
# generated reports + reports.db persisted under ./reports
```

Docker notes
- The image runs as non-root uid 1000 (`reportagent`).
- `.dockerignore` keeps the build context small.
- The base image is pinned by digest (`python:3.12-slim@sha256:...`) and `requirements.txt` pins exact verified package versions for reproducible builds.
- The bind-mounted `./reports` directory must be writable by uid 1000.
- Remove any root-owned database file left by earlier root images before starting the container.

## How it works

```
START -> research -> plan_outline -> retrieve_evidence --fan-out-->
         write_section x N -> synthesize_summary -> evaluate_report
         --[bounded revise loop]--> [human_review] -> compile_report ->
         persist_report -> END
```

| Stage | Purpose |
|---|---|
| **research** | ReAct agent with deterministic query angles, cached web search/fetch, per-run source ledger (`read_state` + verbatim `evidence`) |
| **plan_outline** | Strict JSON outline validated with Pydantic, including per-section retrieval `queries` |
| **retrieve_evidence** | Runs section queries, fetches targeted pages, and builds budgeted evidence packets per section |
| **write_section** | Parallel `Send` fan-out; grounded drafting with inline `[S#]` for Quote-backed sources and `[unverified]` for unsupported claims; optional critic retry |
| **human_review** | Optional final review gate after evaluation/revisions: payload includes summary/evaluation/revision rounds/compact capped audit/sections; approve with no edits compiles, reviewer edits refresh summary/evaluation then compile, reject ends the run |
| **synthesize_summary** | Structured digest from all sections (full bodies or salient sentences) -> grounded executive summary; hard word budget + one grounding retry |
| **evaluate_report** | Report-level rubric score capped by deterministic claim/evidence metrics (summary audited too); flags weak sections |
| **revise_sections** | Rewrites flagged sections from evaluator feedback + evidence packets; bounded rounds |
| **compile_report** | Deterministic claim audit (quotes, figures, coverage gate including summary), refreshes score with final diagnostics, md/html rendering, quality/usage footers |
| **persist_report** | Best-effort SQLite persistence including sources/evidence and token usage |

## Module layout

```
report_agent/
├── config.py          # Settings (env/.env driven: budgets, critic/evaluator, retrieval packets, caches)
├── cache.py           # thread-safe TTL/LRU response cache (LLM + web)
├── llm.py             # ChatOpenAI factory + fallback + per-node thinking policy + cache wrapper
├── state.py           # ReportState (ordered sections, packets, evaluation, usage reducer, review flags)
├── prompts.py         # prompt templates (research/outline/section/critic/evaluator/reviser/summary + untrusted-data rule)
├── json_utils.py      # robust JSON extraction from LLM output
├── citations.py       # SourceRegistry (read_state/evidence), validate_citations, verify_claims, quote selection
├── outline.py         # OutlineSpec/OutlineSectionSpec validation, fallback_outline, normalize_outline
├── retrieval_helpers.py  # section queries/keywords, source ranking/dedupe, evidence packet builder
├── summary_helpers.py # salient sentence selection, summary digest, deterministic fallback
├── writing_helpers.py # section fencing/heading cleanup, fallback section scaffold
├── usage.py           # shared token-usage extraction/accumulation helpers
├── headings.py        # shared heading normalization/anchor helpers
├── text_filter.py     # shared web boilerplate filtering
├── phases.py          # canonical phase ordering, API phase labels, CLI progress labels
├── rubric.py          # unified quality rubric and word-boundary helper
├── stage_utils.py     # shared concern-module helpers (progress, budget status, ordered sections, LLM invoke)
├── research_outline.py # research_node + partial-research distillation + plan_outline_node
├── retrieval_drafting.py # retrieve_evidence_node, write_section_node, critic retry
├── summary_review.py  # synthesize_summary_node, summary validation/retry, human_review_node
├── evaluation_revision.py # evaluate_report_node, revise_report_sections_node, rubric/eval helpers
├── compile_persist.py # compile_report_node, persist_report_node, settings snapshot, output paths
├── tools/research.py  # cached web_search/web_fetch + DNS-pinned SSRF checks + evidence recording
├── nodes.py           # thin compatibility facade re-exporting concern-module nodes/helpers with explicit __all__
├── graph.py           # build_report_graph(): retrieval, Send fan-out, bounded evaluator loop, optional final human review, persistence
├── report.py          # markdown/html rendering, ordering, file writing, usage/evaluation footer
├── evaluation.py      # offline quality harness: rubric metrics + benchmark topics (CLI)
├── persistence.py     # ReportStore — thread-safe SQLite wrapper (WAL, token_usage column)
├── cli.py             # argparse entry point (--interactive, token-usage print)
└── __main__.py        # python -m report_agent
app.py                 # FastAPI server (create_app factory, background workers, /review endpoint)
index.html             # single-page web UI (no external dependencies)
schema.sql             # reports table (applied idempotently on first use)
tests/                 # 290 hermetic tests: persistence, API, citations, claims/evidence, critic, evaluator, retrieval, caching, evaluation harness, fallback, usage, HITL, security, renderer, config/outline, JSON, facade exports, validation, dead-code gate
```

## Testing

```bash
.venv/bin/python -m pytest tests/ -q     # 290 tests, no LLM / network needed
```

What the suite covers:

- `ReportStore`: roundtrip, paging, delete, concurrency, schema including `token_usage`.
- API: task lifecycle with a fake worker, validation, worker Settings propagation, configurable section bounds, lazy DB init, 429 queue limit, library CRUD, download fallbacks, token usage in responses.
- Pipeline features: claim-level evidence/quoted-support verification (summary audit and retry included), section query decomposition and retrieval packets, report evaluator with bounded revision loop, final human-review gate payload/resume refresh, structured summary digests, per-node thinking/token budgets, collision-safe filenames, LLM/web caching, offline evaluation harness, and benchmark rubric.
- Hermetic: no LLM or network calls are made, and semantic verification is disabled by default in tests.
- CI: `.github/workflows/ci.yml` runs the suite plus compileall and the `__all__`-aware AST dead-code/unused-import check (`scripts/check_dead_code.py`).

## Quality evaluation harness

```bash
.venv/bin/python -m report_agent.evaluation --db reports.db
.venv/bin/python -m report_agent.evaluation --db reports.db --compact
```

Scores every saved report offline using deterministic rubric metrics:

- Citation/evidence coverage (sections plus executive summary)
- Supported-claim ratio
- Retrieved-source count and source diversity
- Section-count compliance and word-budget compliance
- Heading duplication and topic keyword coverage
- Diagnostics and the recomputed unified rubric (the persisted evaluator score stays as metadata)

Benchmarks:

- Benchmark topics (solid-state batteries, quantum computing 2025) must pass the rubric threshold and all criteria.
- Golden regression tests cover unverified-heavy reports and low-retrieval/low-diversity sources.
- Exit code is 0 only when all benchmark topics pass.

## Environment

All knobs can be set via `.env`. Start from [`.env.example`](.env.example).

Model and endpoint
- Primary endpoint: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TEMPERATURE`
- Fallback endpoint: `LLM_FALLBACK_BASE_URL`, `LLM_FALLBACK_MODEL`, `LLM_FALLBACK_API_KEY`
- Timeouts and retries: `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`
- Thinking policy: `LLM_ENABLE_THINKING`, `LLM_THINKING_NODES`, `LLM_REASONING_EFFORTS`

Token budgets and run guards
- Per-node budgets: `LLM_MAX_TOKENS`, `LLM_OUTLINE_MAX_TOKENS`, `LLM_SECTION_MAX_TOKENS`, `RESEARCH_MAX_TOKENS`, `SUMMARY_MAX_TOKENS`, `REVISE_MAX_TOKENS`
- Semantic verifier budgets: `SEMANTIC_VERIFICATION_MAX_TOKENS`, `SEMANTIC_VERIFICATION_MAX_CLAIMS`, `SEMANTIC_VERIFICATION_EVIDENCE_CHAR_BUDGET`
- Critic/evaluator budgets: `CRITIC_MAX_TOKENS`, `EVALUATOR_MAX_TOKENS`, `EVALUATOR_OVERVIEW_CHAR_BUDGET`
- Run guards: `RUN_TOKEN_BUDGET`, `RUN_DEADLINE_S`

Research and web
- `RESEARCH_MAX_STEPS` (default 48), `WEB_SEARCH_RESULTS`, `WEB_SEARCH_TIMEOUT_S`
- `WEB_FETCH_MAX_CHARS`, `WEB_FETCH_MAX_BYTES`, `WEB_FETCH_TIMEOUT_S`
- `BRIEF_CHAR_BUDGET`

Retrieval packets
- `SECTION_RETRIEVAL_ENABLED`, `SECTION_RETRIEVAL_QUERIES`, `SECTION_RETRIEVAL_FETCH_TOP`, `SECTION_RETRIEVAL_MAX_PARALLEL`
- `SECTION_PACKET_CHAR_BUDGET`, `SECTION_PACKET_SOURCE_LIMIT`, `SECTION_PACKET_QUOTES_PER_SOURCE`

Claim audit and semantic verification
- Claim audit thresholds: `REPORT_ENABLE_CLAIM_AUDIT`, `CITATION_MIN_COVERAGE`, `EVIDENCE_MIN_OVERLAP`, `EVIDENCE_MIN_COVERAGE`, `REQUIRE_SOURCE_EVIDENCE`
- Semantic verifier toggle: `REPORT_ENABLE_SEMANTIC_VERIFICATION`

Critic, evaluator, and revisions
- Critic: `REPORT_ENABLE_CRITIC`, `CRITIC_MIN_SCORE`
- Evaluator: `REPORT_ENABLE_EVALUATOR`, `EVALUATOR_MIN_SCORE`, `EVALUATOR_MAX_REVISION_ROUNDS`, `EVALUATOR_MAX_SECTIONS_TO_REVISE`
- Human edits: `REPORT_REVISE_HUMAN_EDITS`

Sections and word budgets
- `REPORT_TARGET_SECTIONS`, `REPORT_MIN_SECTIONS`, `REPORT_MAX_SECTIONS`, `SECTION_MAX_PARALLEL`
- Section word budget: `SECTION_WORD_MIN` / `SECTION_WORD_MAX`
- Summary: `SUMMARY_DIGEST_CHAR_BUDGET`, `SUMMARY_WORD_MIN` / `SUMMARY_WORD_MAX`

Caches
- LLM: `LLM_CACHE_ENABLED`, `LLM_CACHE_TTL_S`, `LLM_CACHE_MAX_ENTRIES`
- Web: `WEB_CACHE_ENABLED`, `WEB_CACHE_TTL_S`, `WEB_CACHE_MAX_ENTRIES`

Persistence, output, and API
- Persistence: `REPORT_DB_PATH` (empty disables persistence)
- Output: `REPORT_OUT_DIR`, `REPORT_HTML`
- API server: `API_HOST`, `API_PORT`, `REPORT_MAX_CONCURRENT_RUNS`, `REPORT_MAX_QUEUED_RUNS`, `REPORT_TASK_TTL_SECONDS`, `REPORT_MAX_STORED_TASKS`, `REPORT_API_TOKEN`, `REPORT_CORS_ORIGINS`, `HEALTH_PROBE_TIMEOUT_S`
- Interactive review: `REPORT_INTERACTIVE_REVIEW`

Requirements
- Python 3.10+; packages in [`requirements.txt`](requirements.txt).
- A reachable local model endpoint and outbound web access for research. The agent degrades gracefully and notes gaps if the web is unavailable.
