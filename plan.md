# Report Generation Agent — Design Plan

> **Status (v0.3.0 SOTA pipeline):** All pipeline-quality features implemented:
> per-section critic/retry, deterministic citation/claim/evidence audit with semantic
> verifier, human-in-the-loop review (CLI `--interactive` + API review endpoint),
> section retrieval packets, report evaluator + bounded revision loop, unified rubric,
> structured persistence, multi-provider fallback, and token/cost accounting.
> 290-test hermetic suite + offline benchmark harness. See §8 (backlog) for remaining ideas.

## 1. Goal

An intelligent agent that, given a free-form topic:

1. **Researches** the topic (web search + page reading, ReAct loop),
2. **Creates an outline** (structured JSON with section objectives and key points),
3. **Writes detailed sections** one by one, grounded in the research,
4. **Compiles a professional report** (executive summary, TOC, sections, references) as
   Markdown + HTML files.

The whole thing runs against the **local hosted model** (DeepSeek-V4.1 via
tensorfold-dsv41, OpenAI-compatible API) — no external LLM provider required.

## 2. Runtime / Model

| Item | Value |
|---|---|
| Model | `DeepSeek-V4.1-Flash-1214` (1M context, tool/reasoning capable) |
| Server | tensorfold-dsv41, OpenAI-compatible endpoint `http://localhost:8888/v1` |
| Tool calling | Native tool support (`tools: true` in model capabilities; verified endpoint probe) |
| Thinking mode | Per-node reasoning policy (`LLM_REASONING_EFFORTS`, default `research=high,plan_outline=medium,evaluate_report=medium,semantic_verify=low`; drafting/critic/summary/revise off). DeepSeek-V4.1 returns reasoning separately in `reasoning_content`; raw curl verified `enable_thinking: false` and `true` both keep `content` clean. Token budgets: `RESEARCH_MAX_TOKENS=16384`, `SUMMARY_MAX_TOKENS=1200`, `REVISE_MAX_TOKENS=4096`, outline/section/critic/evaluator budgets in config. |
| LangChain | `1.4.0` — ReAct agent built with `langchain.agents.create_agent` (the ReAct loop: LLM → tool call → observation → …) |
| LangGraph | `1.2.11` — pipeline as a typed `StateGraph` |
| Web access | `ddgs` (search) + `requests` + `lxml` (page text extraction) |

All runtime knobs (endpoint, model id, temperatures, token budgets, section counts,
output dir) live in `report_agent/config.py` and can be overridden via `.env`
(see `.env.example`) or CLI flags.

## 3. Architecture

Two layers:

```
┌────────────────────────────────────────────────────────────────────────┐
│  TOP-LEVEL PIPELINE  (LangGraph StateGraph, deterministic edges)       │
│                                                                       │
│  START ─► research ─► plan_outline ─► retrieve_evidence ─┬► write_section #0 ─┐ │
│                                                          ├► write_section #1 ─┤ │
│                                                          ├► write_section #k ─┤ │
│                                                          └► …                 ─┤ │
│  ─► synthesize_summary ─► evaluate_report ─► [revise_sections ↻ summary → evaluate_report] ─► [human_review?] ─► compile_report ─► persist_report ─► END │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼  (inside the research node)
┌────────────────────────────────────────────────────────────────────────┐
│  REACT RESEARCH SUB-AGENT  (create_agent: LLM + tools loop)           │
│                                                                       │
│  thought ─► action(web_search / web_fetch) ─► observation ─► … ─►     │
│  final research brief with [S#] source markers                       │
└────────────────────────────────────────────────────────────────────────┘
```

**Why ReAct only for research, and a deterministic pipeline for the rest?**
Research is open-ended: how many searches, which pages to open, and whether more
evidence is needed are genuine decisions that benefit from an
*action → observation → reason* loop with tools. Outline planning, section
writing, and compilation are fixed-stage transformations of prior artifacts —
routing them through an LLM "router" with the local DeepSeek-V4.1 model adds latency,
non-determinism, and failure modes for zero benefit. The pipeline is a normal
LangGraph, so a fully agentic router (or a critic/retry loop) can be swapped in
per-stage later without touching the rest.

As of **v0.2.0** the two loop-shaped parts of this diagram are gone:
section writing runs as **N parallel `Send` tasks** (fan-out from
`plan_outline`, concurrency capped by the `SECTION_MAX_PARALLEL`
semaphore; outline order restored at render time via
`report.order_sections`), and a best-effort **`persist_report`** node stores
the finished report in SQLite before `END`.

As of the final-review update, an optional **`human_review`** node (LangGraph
`interrupt()`) sits after the bounded evaluator/revision loop and before
`compile_report` when the graph is built with `interactive=True` (CLI
`--interactive`, API `interactive: true`, or `REPORT_INTERACTIVE_REVIEW=true`).
It pauses the run with the evaluated report context: summary, evaluation
score/issues/flags/revision rounds, compact claim audit summary, outline, and
the section drafts. The caller resumes via `Command(resume=...)` with
`approve`, `edit` (index-keyed section bodies), or `reject`. Reviewer edits
regenerate the summary and rerun evaluation/claim audit before compile without
another automatic revision pass. The graph is always compiled with a
`MemorySaver` checkpointer, so interrupt/resume works in both the CLI and the
API server.

### 3.1 Pipeline nodes

| Node | Kind | Input (state) | Output (state) | Notes |
|---|---|---|---|---|
| `research` | ReAct sub-agent (LLM + tools) | `topic` | `research_brief`, `sources`, `errors` | Up to `max_research_steps` graph steps. Streaming tool-call/observation log to console. Graceful degradation: if the agent is cut off at the step limit, its collected tool results are distilled into a brief by one extra (tool-less) LLM call; if web is unavailable, the brief falls back to the model's internal knowledge. Gaps are recorded in `errors`; per-call token usage is accumulated in `usage` (v0.3.0). |
| `plan_outline` | LLM (strict JSON) + validator | `topic`, `research_brief` | `outline` (sections include per-section retrieval `queries`), `sections=[]` (channel init) | Robust JSON extraction (fences, brace-balancing, trailing-comma repair); Pydantic validation/coercion; section count clamped to `min/max_sections`; retry includes validation feedback. On total parse failure, deterministic fallback outline. |
| `retrieve_evidence` | Deterministic web retrieval + packet builder | `topic`, `outline` (queries), `research_brief`, `sources` | `section_packets` (`{str(idx): packet}`), updated `sources` | Runs up to `SECTION_RETRIEVAL_QUERIES` per section, fetches up to `SECTION_RETRIEVAL_FETCH_TOP` new sources, records evidence/read_state in registry, builds budgeted per-section packets (relevant sources + verbatim quotes + brief extracts). Failures recorded in `errors`, never fatal. |
| `write_section` | LLM, **N parallel instances** (`Send` fan-out) | Send payload: `spec`, `other_headings`, evidence `packet`, word limits, `sources` | appends `{heading, body, index}` to `sections` | One LLM call per section grounded in its evidence packet; cite `[S#]`, mark unsupported `[unverified]`. Concurrency capped by `SECTION_MAX_PARALLEL`; order restored via `order_sections`. Optional critic retry; retries validate word budget and orphan citations. |
| `human_review` *(optional, final-review gate)* | `interrupt()` pause | `sections`, `outline`, `summary`, `report_evaluation`, `revision_rounds`, compact `claim_audit` | `sections` (edited), `review_feedback`, `review_rejected`, `review_metadata`, `final_review_completed`, `review_refresh_required` | Present only when `interactive=True`; runs after the evaluator/revision loop and before compile. First execution pauses with evaluated report context; resume decision (`approve`/`edit`/`reject`) applied; reject terminates graph via conditional route; edits replace bodies by `index`, refresh summary/evaluation, and skip post-review auto-revision. |
| `synthesize_summary` | LLM | structured full-section digest (`_build_summary_digest`) | `summary` | 150–250 words (configurable `SUMMARY_WORD_MIN`/`MAX`) grounded in digest; validated against grounding gates with one retry; full bodies included when budget allows, otherwise salient sentences ranked across entire body; fallback deterministic excerpt covers all sections. |
| `evaluate_report` | LLM rubric + deterministic claim audit | sections, summary, sources, `claim_audit` | `report_evaluation`, `claim_audit`, `usage` | Unified deterministic rubric score governs quality (audits sections + executive summary); LLM score/flags advisory; falls back to deterministic scoring on LLM failure/invalid JSON. |
| `revise_sections` *(bounded)* | LLM per flagged section | evaluator feedback + evidence packet + current body | updated `sections`, `revision_rounds` | Rewrites up to `EVALUATOR_MAX_SECTIONS_TO_REVISE`; rejects <120 chars, word-budget out-of-range, orphan citations; loops to summary/evaluate at most `EVALUATOR_MAX_REVISION_ROUNDS`. |
| `compile_report` | Deterministic | everything | `report_markdown`, `output_paths`, `claim_audit` | Runs `verify_claims` (orphan/missing citations, cited sources without fetched evidence, unsupported quote claims, citation/evidence coverage gates incl. summary), refreshes evaluator score/rubric with final diagnostics, renders title/metadata/summary/TOC/sections/references/data-quality notes/token usage/quality evaluation footer. Writes `.md` (+ optional `.html`). |
| `persist_report` | Deterministic + SQLite | everything | `report_id` | Inserts report (md/html bodies, outline/sections/sources/errors, counts, `token_usage`) via `ReportStore`; best-effort, never fatal; sources include evidence/read_state. |

### 3.2 ReAct research tools

| Tool | Purpose | Details |
|---|---|---|
| `web_search(query)` | Find candidate sources | `ddgs` text search; each result is registered in a per-run `SourceRegistry` (module-level legacy tools use a process-wide registry) and returned with a stable id `[S#]`, title, URL, snippet. |
| `web_fetch(url)` | Read a page in full | `requests` (30 s default timeout, bot UA) → `lxml` text extraction (regex-stripping fallback) → truncated to `web_fetch_max_chars`. |

Both tools are wrapped with wall-clock timeouts and return **structured failure
messages** instead of raising — the ReAct loop must stay alive even when the
network is down, and the agent is instructed to note the gap in its brief.

### 3.3 State schema (`report_agent/state.py`)

```python
class ReportState(TypedDict, total=False):
    topic: str
    research_brief: str                      # ReAct agent's final brief
    sources: list[Source]                    # [{id, title, url, snippet, read_state, evidence}]
    outline: dict                            # {report_title, sections: [{heading, objective, key_points, queries}]}
    section_packets: dict                    # per-section evidence packets keyed by index str
    sections: Annotated[list, _merge_sections]  # parallel fan-out appends; HITL resume replaces by `index`
    claim_audit: dict                        # deterministic claim/evidence audit
    report_evaluation: dict                  # evaluator score/issues/revise target indexes
    revision_rounds: int                     # bounded revision rounds completed
    summary: str
    report_markdown: str
    output_paths: Annotated[list, operator.add]
    report_id: int                           # DB row id once persisted (absent when disabled)
    errors: Annotated[list, operator.add]    # data-quality notes, surfaced in the report footer
    usage: Annotated[dict, _merge_usage]     # cumulative prompt/completion/total tokens (v0.3.0)
    review_feedback: str                     # human notes supplied on HITL resume (v0.3.0)
```

The index-aware `_merge_sections` reducer makes `sections` safe under both
parallelism (fan-out tasks append distinct `index` values) and HITL resume
(a full ordered list is merged back, replacing bodies by `index`).
`_merge_usage` sums token counters across parallel writes. `errors`/
`output_paths` use append-only `operator.add` reducers, safe under retries.

## 4. Module layout

```
report_agent/
├── __init__.py          # public exports: build_report_graph, Settings
├── __main__.py          # python -m report_agent …
├── config.py            # Settings dataclass; .env / env-var driven
├── llm.py               # ChatOpenAI factory + get_llm_with_fallback (multi-provider failover)
├── state.py             # ReportState (index-aware sections reducer, usage reducer, review_feedback)
├── prompts.py           # every prompt template (research, outline, section, critic, summary + untrusted-data rule)
├── json_utils.py        # robust JSON extraction (fences / brace balance / repair)
├── citations.py         # SourceRegistry + validate_citations (deterministic [S#] audit)
├── outline.py           # OutlineSpec validation + fallback/normalize outline
├── retrieval_helpers.py # section queries/keywords, source ranking/dedupe, evidence packets
├── summary_helpers.py   # salient sentence selection + summary digest/fallback
├── writing_helpers.py   # section fence/heading cleanup + fallback scaffold
├── usage.py             # shared token-usage helpers
├── headings.py          # shared heading normalization/anchor helpers
├── text_filter.py       # shared web boilerplate filtering
├── phases.py            # canonical phase ordering/labels
├── rubric.py            # unified quality rubric + section word-boundary helper
├── stage_utils.py       # shared concern-module helpers (progress, budget, ordered sections, LLM invoke)
├── research_outline.py  # research_node + distillation + plan_outline_node
├── retrieval_drafting.py # retrieve_evidence_node, write_section_node, critic retry
├── summary_review.py    # synthesize_summary_node, summary validation/retry, human_review_node
├── evaluation_revision.py # evaluate_report_node, revise_report_sections_node, rubric/eval helpers
├── compile_persist.py   # compile_report_node, persist_report_node, snapshot/output paths
├── tools/
│   ├── __init__.py
│   └── research.py      # web_search, web_fetch ReAct tools + html→text
├── nodes.py             # thin compatibility facade re-exporting concern-module nodes/helpers (__all__)
├── graph.py             # build_report_graph(settings, interactive=False): Send fan-out + bounded evaluator loop + optional final human_review
├── persistence.py       # ReportStore — SQLite WAL, thread-safe (schema from schema.sql)
├── report.py            # markdown/html rendering + file persistence
└── cli.py               # argparse CLI (incl. --interactive review, token-usage printout)

# project root — added in v0.2.0
app.py                   # FastAPI server: task API, background worker threads, static UI
index.html               # web UI (vanilla JS + hand-written CSS; no CDN deps, works offline)
schema.sql               # `reports` table DDL (single source of truth; embedded fallback in persistence.py)
tests/                   # pytest suite (290 tests): persistence, API, citations, claims/evidence, critic, evaluator, retrieval, caching, evaluation harness, fallback, usage, HITL, security, renderer, config/outline, JSON, facade exports, validation, dead-code gate
Dockerfile, docker-compose.yml   # non-root uid 1000 containerized API server (ports + host-gateway extra_hosts)
```

**Extension points (refactor/enhance later):**

| Enhancement | Where | Status |
|---|---|---|
| Swap/add research tools (news API, local corpora, RAG) | `tools/research.py` + register in `nodes.research_node` | ⏳ backlog |
| Parallel section writing | `graph.route_after_outline` → one `Send` per section + `SECTION_MAX_PARALLEL` semaphore | ✅ **done in v0.2.0** (order restored via `report.order_sections`) |
| Per-section critic/retry | inside `nodes.write_section_node` + `prompts.CRITIC_SYSTEM` + `config.critic_*` | ✅ **done in v0.3.0** (score + one retry, off by default via `REPORT_ENABLE_CRITIC`) |
| Citation validator | `citations.validate_citations` called from `compile_report_node` | ✅ **done in v0.3.0** (deterministic `[S#]` audit → data-quality footer) |
| Human-in-the-loop review | `human_review` node + `interrupt()` (`interactive=True`), CLI `--interactive`, API `POST /api/tasks/{id}/review`, UI review panel | ✅ **done as final review gate after evaluator/revision loop** |
| API exposure / Web UI | `app.py` + `index.html`; graph is dependency-injectable via `build_report_graph(settings)` | ✅ **done in v0.2.0** (POST `/api/reports`, task polling, report library, downloads, delete; Docker) |
| Persistence of reports | `schema.sql` + `persistence.ReportStore` + `persist_report` graph node | ✅ **done in v0.2.0** (WAL mode, path-keyed init lock, 30 s busy timeout) |
| Multi-provider fallback | `llm.get_llm_with_fallback` + `config.fallback_*` | ✅ **done in v0.3.0** (per-call failover on connection errors) |
| Token/cost accounting | `usage` state reducer + `token_usage` DB column + footer/UI display | ✅ **done in v0.3.0** |

## 5. Robustness strategy

- **Retries:** `max_retries=2` on the chat model (network hiccups on the local
  server), plus per-node try/except with deterministic fallbacks so the pipeline
  *always* produces a report.
- **JSON discipline:** outline parsed by `json_utils.extract_json` (direct →
  fenced → brace-balanced → trailing-comma repair) with a hardcoded fallback outline.
- **Token budgets:** research brief truncated to `brief_char_budget` chars before
  reaching writer prompts; per-node `max_tokens` ceilings.
- **Recursion cap:** ReAct agent runs with an explicit `recursion_limit`
  (`max_research_steps`); a blown limit degrades to "brief-so-far + fallback note".
- **Data-quality transparency:** every degradation is appended to `state["errors"]`
  and printed in the report's "Data quality notes" footer.

## 6. Output format

`reports/<timestamp>-<slug>.md` and `.html`, structured as:

```
# <Report Title>
*Topic / Generated / Generator metadata*

## Executive Summary          (2–3 paragraphs)
## Table of Contents          (anchor links)
## 1. <Section heading>       (detailed body, [S#] inline citations)
…
## References                 (numbered, matches [S#] ids)
---                            (data-quality notes, if any)
*Generated automatically on …*
```

## 7. Usage

```bash
cd 1-build-agent
.venv/bin/python -m report_agent "Solid-state battery technology and commercialization" \
    --sections 5 --out reports
```

See `README.md` for all flags.

## 8. Future enhancements (backlog)

Ideas not yet implemented, roughly ordered by value/effort. Each is small
enough to land without a redesign of the pipeline.

### 8.1 API & web UI

- **Task cancellation** — `POST /api/tasks/{id}/cancel` sets a flag the
  worker checks between streamed graph chunks; the run is aborted and marked
  `cancelled` (free-ish: the stream loop already runs per-chunk).
- **Persistent task queue** — the task registry is in-memory and lost on
  restart. Move it to a `tasks` table in the same SQLite DB so restarts can
  reap orphans and the UI can show task history.
- **Streaming progress** — replace the 2.5 s polling loop with SSE
  (`/api/tasks/{id}/events`) or a WebSocket; the graph stream already emits
  per-node updates the worker could forward verbatim.
- **Section retry / regenerate** — re-run `write_section` for outline index k
  from the UI; everything needed (outline, brief, sources) is already
  persisted in the DB row.
- **Research cache** — key research briefs by normalized topic hash; reuse a
  cached brief (< N hours old) and skip the 2–5 min ReAct research stage on
  repeat topics.
- **API auth + rate limiting** — bearer token auth is implemented (`REPORT_API_TOKEN`, UI token input/header); per-IP rate limiting for `POST /api/reports` remains backlog.

### 8.2 Pipeline quality

> ✅ **All five items below shipped in v0.3.0** — see §9 for the implementation
> details (as-built notes there where the design evolved during implementation).

- **Per-section critic/retry** — a cheap LLM critic scores each drafted body
  against its spec (coverage, citations, word budget); one retry with the
  critique attached. New node between the fan-out and `synthesize_summary`.
- **Citation validator** — deterministic pass checking every `[S#]` in the
  section bodies resolves to a registry id; orphan or missing citations go
  into `errors` (feeds the data-quality footer).
- **Human-in-the-loop review** — dedicated `human_review` node calling `interrupt()` (wired only when `interactive=True`) as the final review gate after evaluation/revisions with approve/edit/reject resume, edit refresh, and provenance.
- **Multi-provider fallback** — add a second endpoint (e.g. OpenRouter) in
  `config.py`/`llm.py`; per-node failover when the local server is down.
- **Token/cost accounting** — sum per-node usage from LLM responses into a
  DB column; surface total tokens + wall time in the UI report card.

## 9. Pipeline Quality — Implementation Plan (v0.3.0) ✅ Shipped

> **Status: all five items implemented; 290-test suite green.**
> As-built notes where the design evolved during implementation:
> - §9.5 HITL: instead of `interrupt_before=["synthesize_summary"]`, we added
>   a dedicated `human_review` node that calls `interrupt()` itself, wired in
>   only when `interactive=True` (cleaner graph topology, no conditional
>   compile-time edges). The node now sits after the bounded evaluator/revision
>   loop and before compile as the final-review gate. The API exposes a single
>   `POST /api/tasks/{id}/review`
>   endpoint (approve / reject / edit in one body) rather than separate
>   `/approve` + `/reject` routes.
> - §9.4: the token footer in `render_markdown` shows token counts (wall time
>   display is a §8.3 follow-up).

Implementation order: **2 → 1 → 4 → 5 → 3** (simplest first, biggest last).

### 9.1 Citation validator (deterministic, no LLM)

**Goal:** After all sections are written, a pure-Python pass checks every
`[S#]` token in section bodies against the source registry. Orphan citations
(referenced id not in registry) and sections with zero citations produce
entries in `state["errors"]` (surfaced in the report footer).

**Changes:**

| File | Change |
|------|--------|
| `report_agent/citations.py` | Add `validate_citations(sections, sources) -> list[str]` — regex-extracts `[S#]` tokens, checks membership in `{s["id"] for s in sources}`, returns issue strings. |
| `report_agent/nodes.py` | In `compile_report_node`, call `validate_citations(sections, sources)` and extend `errors` before rendering. |
| `tests/test_citations.py` (new) | Unit tests: valid refs pass; orphan `[S99]` flagged; zero-citation section warns; empty sources → all flagged. |

### 9.2 Per-section critic/retry

**Goal:** After each section is drafted, a cheap LLM call scores it against
the spec (coverage of key points, citation density, word budget). If the
score is below a threshold, the section is retried once with the critique
appended to the prompt.

**Changes:**

| File | Change |
|------|--------|
| `report_agent/prompts.py` | Add `CRITIC_SYSTEM` constant and `critic_prompt(spec, body, word_min, word_max)` builder. Critic returns JSON: `{"score": 0–10, "issues": [...], "suggestions": "..."}`. |
| `report_agent/config.py` | Add `critic_enabled: bool` (env `REPORT_ENABLE_CRITIC`, default `False`), `critic_min_score: float` (default `5.0` on the 0-10 prompt scale), `critic_max_tokens: int` (default 512). |
| `report_agent/nodes.py` | In `write_section_node`: after the initial LLM call, if `settings.critic_enabled`, call the critic. Parse score via `extract_json`. If score < threshold, append critique to the original prompt and retry once. Record outcome in `errors`. |
| `tests/test_critic.py` (new) | Mock LLM: low-score response → assert retry was attempted (two LLM calls). High-score → no retry. Critic failure → no retry, original body kept. |

**Design notes:**
- Critic runs *inside* `write_section_node` (no graph topology change).
  Each parallel task independently criticizes + retries.
- Critic LLM call uses `temperature=0` for determinism.
- Max one retry (no loops). On critic failure, keep original body.

### 9.3 Multi-provider fallback

**Goal:** If the primary LLM endpoint is unreachable or returns a
connection-level error, transparently fall back to a secondary endpoint
(e.g. OpenRouter). Failover is per-call, not sticky.

**Changes:**

| File | Change |
|------|--------|
| `report_agent/config.py` | Add `fallback_base_url`, `fallback_model`, `fallback_api_key` fields (env: `LLM_FALLBACK_BASE_URL`, `LLM_FALLBACK_MODEL`, `LLM_FALLBACK_API_KEY`). Empty URL disables fallback. |
| `report_agent/llm.py` | Add `get_llm_with_fallback(settings, **kw)` that tries primary; on `openai.APIConnectionError` / `openai.APITimeoutError` retries via fallback endpoint. Logs which provider served the call. If fallback is not configured, re-raises. |
| `report_agent/nodes.py` | Replace `get_llm(...)` calls with `get_llm_with_fallback(...)` (4 call-sites: research, outline, section, summary). |
| `.env.example` | Document the three new env vars. |
| `tests/test_llm_fallback.py` (new) | Mock: primary raises `APIConnectionError` → assert fallback client used. Fallback not configured → error propagates. Both healthy → primary used. |

### 9.4 Token / cost accounting

**Goal:** Track prompt/completion tokens per LLM call, accumulate totals per
run, persist in the DB, and display in the report footer + UI.

**Changes:**

| File | Change |
|------|--------|
| `report_agent/state.py` | Add `usage: Annotated[dict, _merge_usage]` where `_merge_usage` sums int values across parallel writes. |
| `report_agent/nodes.py` | After each LLM response, extract `response.usage_metadata` (or `response.usage`), add to `state["usage"]`. For the research agent, accumulate across streamed chunks. |
| `report_agent/persistence.py` | Add `token_usage TEXT NOT NULL DEFAULT '{}'` to `_FALLBACK_SCHEMA`. In `ReportStore.__init__`, run `ALTER TABLE reports ADD COLUMN token_usage TEXT DEFAULT '{}'` inside try/except (idempotent for existing DBs). Add to `save_report` cols and `get_report` parse. |
| `schema.sql` | Add `token_usage TEXT NOT NULL DEFAULT '{}'` to the `CREATE TABLE reports` DDL. |
| `report_agent/report.py` | In `render_markdown`, add footer line: `*LLM usage: {prompt} prompt + {completion} completion = {total} total tokens*`. |
| `report_agent/nodes.py` (`persist_report_node`) | Serialize `state["usage"]` into the record's `token_usage` JSON column. |
| `app.py` | `ReportDetail`/task responses expose `token_usage`; `_worker` accumulates usage from stream chunks. |
| `index.html` | Report/task APIs expose token usage; UI render display of token counts + wall time remains a §8.3 follow-up. |
| `tests/test_usage.py` (new) | Unit test: `_merge_usage` reducer sums correctly. `render_markdown` includes token footer when usage present. |

### 9.5 Human-in-the-loop review

**Goal:** Pause the pipeline after the bounded evaluator/revision loop and
before `compile_report` so a human can perform the final review / edit of the
evaluated report. The interrupt payload presents the summary, evaluation
score/issues/flags/revision rounds, compact claim audit summary, outline, and
sections. On approval with no edits, the pipeline compiles and persists the
evaluated report. On reviewer edits, the pipeline applies edits, regenerates
the summary, reruns evaluation/claim audit, skips further automatic revision,
then compiles and persists. Reject terminates without writing files or a row.

**Changes:**

| File | Change |
|------|--------|
| `report_agent/graph.py` | `build_report_graph(settings, interactive=False)`: when `interactive=True`, adds `human_review` after the evaluator/revision loop and before `compile_report`; conditional reject route ends the graph; reviewer edits route through summary/evaluation refresh before compile. |
| `report_agent/state.py` | Adds `review_feedback`, `review_rejected`, `review_metadata`, `final_review_completed`, and `review_refresh_required` fields. |
| `report_agent/nodes.py` | `human_review_node` calls `interrupt()` with final-review payload, applies approve/edit/reject decisions, records final-review provenance (`stage`, score/round snapshots, edited indices), sets final-review refresh flags, and fails closed on invalid actions. |
| `report_agent/cli.py` | `--interactive` prompts for final approve/edit/cancel after evaluation/revisions, displays summary/evaluation/claim audit context, resumes via `Command(resume=...)`, and streams/announces remaining node updates. |
| `app.py` | `TaskState.status` gains `awaiting_review` and `review_payload` carries the evaluated report context; `POST /api/tasks/{id}/review` atomically claims and resumes the stored graph+MemorySaver in the concurrency-limited worker pool. |
| `index.html` | Final-review dialog presents summary, evaluation score/issues/flags/revision rounds, compact claim audit details, editable section textareas, and approve/reject controls; edits and feedback are sent to the resume endpoint. |
| `tests/test_hitl.py`, `tests/test_evaluator.py`, `tests/test_api.py` | Cover final-review graph structure/routing, payload/provenance, approve/edit/reject resume paths, summary/evaluation refresh after edits, API payload/phase sync, UI controls/phases, and evaluator human-edit protection. |

**Design notes:**
- **Final-review semantics:** Reject occurs after evaluation/revisions, so
  evaluation/revision tokens are already consumed before cancellation.
- **Edit refresh:** Reviewer edits regenerate the summary and rerun
  evaluation/claim audit before compile; `final_review_completed` prevents an
  automatic revision pass after the reviewer's decision. Compile clears stale
  `needs_revision`/`revise_sections` metadata after final review and marks
  `post_review_revision_skipped` when pending revisions were intentionally skipped.
- **Edit validation:** Whitespace-only reviewer edits are rejected by API
  validation and ignored defensively by `human_review_node`.
- **Review payload cap:** Compact claim-audit payload issues are capped to 20
  entries with a total `issue_count`; CLI/UI display the total count.
- **UI progress strip:** Optional revision is mapped to the evaluation phase and
  not marked completed when skipped.
- **Checkpointer lifetime:** The compiled graph (with its `MemorySaver`) is
  stored in `app.state.graphs[task_id]` for the duration of the task. The
  in-memory checkpointer means the review state is lost on server restart —
  acceptable for v1. A SQLite-backed checkpointer is a follow-up (§8.1
  "Persistent task queue").
- **Concurrency:** While a task is in `awaiting_review`, it does not hold
  the run semaphore (released after the interrupt). The semaphore is
  re-acquired on resume.
- **CLI path:** Single process, `input()` prompts; resumed graph streams and
  announces remaining node updates. No semaphore concern.

### 9.6 Migration / backward-compat notes

- New `token_usage` column: handled by `ALTER TABLE … ADD COLUMN` in
  `ReportStore.__init__` (wrapped in try/except). Existing DBs without the
  column get it on first open after upgrade.
- `critic_enabled` defaults to `False` — no behaviour change until the user
  opts in via `REPORT_ENABLE_CRITIC=true`.
- `interactive` defaults to `False` (`REPORT_INTERACTIVE_REVIEW=false`) — existing CLI/API calls are
  unaffected unless `--interactive`, `REPORT_INTERACTIVE_REVIEW=true`, or the API review flow is explicitly used.
- Multi-provider fallback is inactive unless `LLM_FALLBACK_BASE_URL` is set.

### 9.7 Test plan

| New test file | Coverage |
|---|---|
| `tests/test_citations.py` | `validate_citations`: valid, orphan, missing, empty-sources. |
| `tests/test_critic.py` | Critic scores low → retry; high → pass; critic LLM error → no retry. |
| `tests/test_llm_fallback.py` | Primary down → fallback used; fallback unset → raise; both up → primary. |
| `tests/test_usage.py` | `_merge_usage` reducer; `render_markdown` includes token footer. |
| `tests/test_hitl.py` | Graph structure/interrupt node payload, final-review routing, approve/edit/reject semantics and provenance, edit refresh/resume paths, reducer merging, CLI resume streaming, reject path marks task failed. |

All existing tests must still pass after each item is landed (current: 290 tests
hermetic + green). SOTA additions: claim-level evidence gate, section retrieval packets,
report evaluator/revision loop, structured summary digest, per-node thinking/token budgets
+ LLM/web caches, and offline evaluation harness/benchmarks.

### 8.3 Ops & testing

- **e2e smoke test** — an optional `pytest.mark.e2e` test that runs the real
  pipeline against the live model with 3 sections; skipped by default, run
  deliberately (10–25 min).
- **CLI library commands** — `report_agent list / show / delete` against the
  SQLite DB, plus a `--db` flag, so the CLI and API share the same library.
- **Containerized model server** — a compose profile that also brings up the
  local model server, making the whole stack one `docker compose up`.
- **Observability** — structured JSON logs and per-run timing artifacts
  (phase durations, tokens, retries) next to the report files.
