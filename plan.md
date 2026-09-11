# Report Generation Agent — Design Plan

> **Status (v0.2.0):** core pipeline built and hardened. Completed extensions:
> parallel section writing (`Send` fan-out), SQLite persistence (`persist_report` node +
> `ReportStore`), FastAPI server + web UI (`app.py` / `index.html`), Docker packaging,
> and a pytest suite (27 tests, `tests/`). See §4 (extension table) and §8 (backlog).

## 1. Goal

An intelligent agent that, given a free-form topic:

1. **Researches** the topic (web search + page reading, ReAct loop),
2. **Creates an outline** (structured JSON with section objectives and key points),
3. **Writes detailed sections** one by one, grounded in the research,
4. **Compiles a professional report** (executive summary, TOC, sections, references) as
   Markdown + HTML files.

The whole thing runs against the **local hosted model** (SGLang, OpenAI-compatible API)
— no external LLM provider required.

## 2. Runtime / Model

| Item | Value |
|---|---|
| Model | `RadixArk/Qwen3.8-27B-NVFP4` (Qwen 3.5-arch, NVFP4 quant) |
| Server | SGLang, OpenAI-compatible endpoint `http://localhost:30000/v1` |
| Tool calling | Native, via `qwen3_coder` tool-call parser (verified working) |
| Thinking mode | Off by default (`LLM_ENABLE_THINKING=false`). On this SGLang deployment Qwen3's chain-of-thought leaks into `content` (with `reasoning_content` empty), which corrupts structured output — so it is suppressed via `chat_template_kwargs` unless a reasoning-aware setup is in use. |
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
│  START ─► research ─► plan_outline ─┬► write_section #0 ─┐           │
│                                     ├► write_section #1 ─┤  Send     │
│                                     ├► write_section #k ─┤  fan-out  │
│                                     └► …                ─┤  (x N,    │
│                                        all N tasks done ►┤  parallel) │
│  ─► synthesize_summary ─► compile_report ─► persist_report ─► END    │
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
routing them through an LLM "router" with a local 27B model adds latency,
non-determinism, and failure modes for zero benefit. The pipeline is a normal
LangGraph, so a fully agentic router (or a critic/retry loop) can be swapped in
per-stage later without touching the rest.

As of **v0.2.0** the two loop-shaped parts of this diagram are gone:
section writing runs as **N parallel `Send` tasks** (fan-out from
`plan_outline`, concurrency capped by the `SECTION_MAX_PARALLEL`
semaphore; outline order restored at render time via
`report.order_sections`), and a best-effort **`persist_report`** node stores
the finished report in SQLite before `END`.

### 3.1 Pipeline nodes

| Node | Kind | Input (state) | Output (state) | Notes |
|---|---|---|---|---|
| `research` | ReAct sub-agent (LLM + tools) | `topic` | `research_brief`, `sources`, `errors` | Up to `max_research_steps` graph steps. Streaming tool-call/observation log to console. Graceful degradation: if the agent is cut off at the step limit, its collected tool results are distilled into a brief by one extra (tool-less) LLM call; if web is unavailable, the brief falls back to the model's internal knowledge. Gaps are recorded in `errors`. |
| `plan_outline` | LLM (strict JSON) + validator | `topic`, `research_brief` | `outline`, `sections=[]` (channel init) | Robust JSON extraction (fences, brace-balancing, trailing-comma repair); section count clamped to `min/max_sections`. On total parse failure, a deterministic fallback outline (6 canonical sections) is used. |
| `write_section` | LLM, **N parallel instances** (`Send` fan-out) | Send payload per task: `spec`, `other_headings`, truncated brief, word limits | appends `{heading, body, index}` to `sections` (append-only reducer) | One LLM call per section; all N tasks run **concurrently** (capped by `SECTION_MAX_PARALLEL`). Writer sees: section spec, all other headings (continuity), truncated research brief (token budget). 350–600 words, inline `[S#]` citations. Completion order is nondeterministic — each section carries its outline `index`, `report.order_sections` restores outline order at render time. |
| `synthesize_summary` | LLM | `sections` (truncated digest) | `summary` | 150–250 word executive summary. Deterministic fallback if the LLM fails. |
| `compile_report` | Deterministic | everything | `report_markdown`, `output_paths` | Renders the final document: title, metadata block, executive summary, TOC with anchor links, numbered sections, references list, data-quality notes, footer. Writes `.md` (+ optional `.html` via the `markdown` lib). |
| `persist_report` | Deterministic + SQLite | everything | `report_id` | Inserts the finished report (md/html bodies, outline/sections/sources/errors as JSON, counts) into `reports.db` via `persistence.ReportStore`. Best-effort: failures are recorded in `errors`, never fatal. Disabled when `REPORT_DB_PATH` is empty. |

### 3.2 ReAct research tools

| Tool | Purpose | Details |
|---|---|---|
| `web_search(query)` | Find candidate sources | `ddgs` text search; each result is registered in a process-wide `SourceRegistry` and returned with a stable id `[S#]`, title, URL, snippet. |
| `web_fetch(url)` | Read a page in full | `requests` (20 s timeout, bot UA) → `lxml` text extraction (regex-stripping fallback) → truncated to `web_fetch_max_chars`. |

Both tools are wrapped with wall-clock timeouts and return **structured failure
messages** instead of raising — the ReAct loop must stay alive even when the
network is down, and the agent is instructed to note the gap in its brief.

### 3.3 State schema (`report_agent/state.py`)

```python
class ReportState(TypedDict, total=False):
    topic: str
    research_brief: str                      # ReAct agent's final brief
    sources: list[Source]                    # [{id, title, url, snippet}]
    outline: dict                            # {report_title, sections: [{heading, objective, key_points}]}
    sections: Annotated[list, operator.add]  # append-only drafts [{heading, body, index}] — filled by parallel Send fan-out
    summary: str
    report_markdown: str
    output_paths: Annotated[list, operator.add]
    report_id: int                           # DB row id once persisted (absent when disabled)
    errors: Annotated[list, operator.add]    # data-quality notes, surfaced in the report footer
```

Append-only reducers (`operator.add`) make `sections`/`errors`/`output_paths`
safe under retries and parallelism — `sections` is in fact written by the
**parallel `Send` fan-out** (v0.2.0), which this reducer design anticipated.

## 4. Module layout

```
report_agent/
├── __init__.py          # public exports: build_report_graph, Settings
├── __main__.py          # python -m report_agent …
├── config.py            # Settings dataclass; .env / env-var driven
├── llm.py               # ChatOpenAI factory pointed at the local SGLang server
├── state.py             # ReportState + Source/Outline types
├── prompts.py           # every prompt template (research, outline, section, summary)
├── json_utils.py        # robust JSON extraction (fences / brace balance / repair)
├── citations.py         # SourceRegistry — dedup + stable [S#] ids
├── tools/
│   ├── __init__.py
│   └── research.py      # web_search, web_fetch ReAct tools + html→text
├── nodes.py             # the six pipeline node functions
├── graph.py             # build_report_graph(): nodes + Send fan-out + persist edge
├── persistence.py       # ReportStore — SQLite WAL, thread-safe (schema from schema.sql)
├── report.py            # markdown/html rendering + file persistence
└── cli.py               # argparse CLI with live progress output

# project root — added in v0.2.0
app.py                   # FastAPI server: task API, background worker threads, static UI
index.html               # web UI (vanilla JS + hand-written CSS; no CDN deps, works offline)
schema.sql               # `reports` table DDL (single source of truth; embedded fallback in persistence.py)
tests/                   # pytest: test_persistence.py (11), test_api.py (16)
Dockerfile, docker-compose.yml   # containerized API server (network_mode: host)
```

**Extension points (refactor/enhance later):**

| Enhancement | Where | Status |
|---|---|---|
| Swap/add research tools (news API, local corpora, RAG) | `tools/research.py` + register in `nodes.research_node` | ⏳ backlog |
| Add a stage (e.g. per-section critic/retry) | new node in `nodes.py` + edge in `graph.py` | ⏳ backlog |
| Parallel section writing | `graph.route_after_outline` → one `Send` per section + `SECTION_MAX_PARALLEL` semaphore | ✅ **done in v0.2.0** (order restored via `report.order_sections`) |
| Human-in-the-loop review | `interrupt_before=[...]` on the compiled graph | ⏳ ready to wire (graph already compiled with `MemorySaver` checkpointer) |
| API exposure / Web UI | `app.py` + `index.html`; graph is dependency-injectable via `build_report_graph(settings)` | ✅ **done in v0.2.0** (POST `/api/reports`, task polling, report library, downloads, delete; Docker) |
| Persistence of reports | `schema.sql` + `persistence.ReportStore` + `persist_report` graph node | ✅ **done in v0.2.0** (WAL mode, path-keyed init lock, 30 s busy timeout) |
| Different provider | `llm.py` + `config.py` only | ⏳ backlog |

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
- **API auth + rate limiting** — bearer token from env for the
  Docker-exposed service; cap `POST /api/reports` per IP.

### 8.2 Pipeline quality

- **Per-section critic/retry** — a cheap LLM critic scores each drafted body
  against its spec (coverage, citations, word budget); one retry with the
  critique attached. New node between the fan-out and `synthesize_summary`.
- **Citation validator** — deterministic pass checking every `[S#]` in the
  section bodies resolves to a registry id; orphan or missing citations go
  into `errors` (feeds the data-quality footer).
- **Human-in-the-loop review** — `interrupt_before=["synthesize_summary"]`
  with the existing checkpointer; UI shows the outline/drafts for approval or
  edits before final compilation.
- **Multi-provider fallback** — add a second endpoint (e.g. OpenRouter) in
  `config.py`/`llm.py`; per-node failover when the local server is down.
- **Token/cost accounting** — sum per-node usage from LLM responses into a
  DB column; surface total tokens + wall time in the UI report card.

### 8.3 Ops & testing

- **e2e smoke test** — an optional `pytest.mark.e2e` test that runs the real
  pipeline against the live model with 3 sections; skipped by default, run
  deliberately (10–25 min).
- **CLI library commands** — `report_agent list / show / delete` against the
  SQLite DB, plus a `--db` flag, so the CLI and API share the same library.
- **Containerized model server** — a compose profile that also brings up
  SGLang, making the whole stack one `docker compose up`.
- **Observability** — structured JSON logs and per-run timing artifacts
  (phase durations, tokens, retries) next to the report files.
