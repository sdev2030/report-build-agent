# Active Parallel Multi-Agent Roster

## Agent 1: Scrum Master & Orchestrator
* **Role:** Product manager and workflow dispatcher.
* **Task:** Breaks down user requests into parallel engineering tasks. Collects parallel agent outputs and combines them into the project.

## Agent 2: Database Engineer
* **Role:** Data persistence expert.
* **Task:** Works in parallel. Natively designs and modifies database schemas or migrations (`schema.sql`).

## Agent 3: Backend Engineer
* **Role:** Business logic specialist.
* **Task:** Works in parallel. Writes and refactors API routes and backend services in `app.py`.

## Agent 4: UI/UX Frontend Engineer
* **Role:** Interface designer.
* **Task:** Works in parallel. Crafts modern HTML5/Tailwind layouts and JavaScript interactions in `index.html`.

## Agent 5: QA & DevOps Auditor
* **Role:** Quality gatekeeper.
* **Task:** Executes terminal tests (`black`, `flake8`, `docker compose`) only *after* all parallel agents have submitted their file updates.

# Learned Context (report-agent build, 2026-09-08)

## Environment facts (verified against the live endpoint)
- Local DeepSeek-V4.1: `http://localhost:8888/v1`, model `DeepSeek-V4.1-Flash-1214` (served by the tensorfold-dsv41 container `dsv41-1017-exl3-tf`, host port 8888), key `tensorfold` (endpoint accepts requests without enforcing auth). Verified probe: `/v1/models` reports 1,048,576 context, tools and reasoning capabilities; `/v1/chat/completions` returns clean `content` with reasoning separated into `reasoning_content`.
- **Thinking control:** DeepSeek defaults to reasoning effort `high`; the app suppresses reasoning via `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` in `report_agent/llm.py`, controlled by `LLM_ENABLE_THINKING` (default off). Verified via raw curl that `chat_template_kwargs` with `enable_thinking: false` and `reasoning_effort: none` both return reasoning-free content.
- DeepSeek-V4.1 supports native tool calling; LangGraph `recursion_limit` counts super-steps (model/tool turns), so `RESEARCH_MAX_STEPS=32` can be reached before the prompt's 14-tool-call budget. Raise to ~48 for research-heavy topics or enforce a tool-call counter.
- Timing (thinking off): short chat ~5–15 s; research ~2–5 min; full 3-section e2e ~10–25 min.

## Gotchas discovered during build (do not relearn)
- Use `langchain.agents.create_agent` (NOT the deprecated `create_react_agent`).
- langchain-core 1.6+: `@tool` takes the tool name **positionally** — `@tool("web_search", description=...)`. `@tool(name=...)` raises `TypeError: tool() got an unexpected keyword argument 'name'` (bit us in the API e2e on 2026-09-09).
- `graph.get_state(config)` raises on a graph compiled without a checkpointer → compile with `checkpointer=MemorySaver()` (from `langgraph.checkpoint.memory`) so the CLI can read final state (`output_paths`).
- CLI: `sys.stdout.reconfigure(line_buffering=True)` in `main()`, else piped/teed progress lines arrive out of order.
- Research tools (`web_search`/`web_fetch`) never raise; they return structured failure text — paywalls and bot-detection happen regularly.
- `normalize_outline` validates with Pydantic (`OutlineSpec`) and pads/truncates to `min/max_sections`; `fallback_outline` now honors requested counts up to 12 (no longer capped at 6). Outline retries include validation-error feedback in the prompt.
- Research cut-off rescue: if the agent stops without a final brief, `research_node` distills the collected tool notes into a brief via one tool-less LLM call (`prompts.DISTILL_SYSTEM`), falling back to raw concatenation. This fired for real in the API e2e (2026-09-09, quantum-computing topic): server log shows `!! research agent error: Recursion limit of 32 reached` but the brief was complete (4.5k chars) and the report finished fine. For research-heavy topics, raising `RESEARCH_MAX_STEPS` to ~48 avoids the rescue.
- DB `md_path`/`html_path` are constrained to the configured output root for API download/delete; the API worker resolves requested `out_dir` under `REPORT_OUT_DIR` (rejects traversal/absolute escapes). Run the server from the project root for CLI-generated relative `reports/` paths; API runs store resolved absolute paths. Docker uses `REPORT_DB_PATH=/app/reports/reports.db` consistently.
- DeepSeek-V4.1-Flash-1214 (served by tensorfold-dsv41 on localhost:8888) has a large context/output allowance, but keep generated UI assets compact/offline (index.html is ~12.3KB, hand-rolled CSS, no Tailwind CDN); if it grows, split into `index.html` + `static/*.js` and mount `StaticFiles` in `app.py`.
- HTML rendering bug (fixed 2026-09-09): old `_inject_heading_ids` emitted `<h2> id="…">…</2>></h2>` (space after the opening tag + `open_tag[2:]` typo), which made `id=` render visibly inside titles and left every heading without an anchor, so all TOC links were dead; references were also emitted as bare URLs (not clickable). Fixed: headings get real `id` attributes (GitHub-style, with `-1`/`-2` dedupe suffixes), references render as `[Title](url)` via `_md_link` (escapes `[`/`]` in titles, wraps `<url>` when URL has `()`/whitespace), and the HTML `<title>` is set to the report title. When verifying rendered output: assert every TOC `#anchor` resolves to an `id`, and that `</2>` / `> id=` do not occur.

## Running & testing
- E2E (CLI): `.venv/bin/python -m report_agent "topic" [--sections 3 --out DIR]` (run in foreground with timeout ~2400 + `tee` log; background jobs die with the tool process group).
- E2E (API): start `uvicorn app:app --port 8010` in the background *inside one* foreground bash call, `POST /api/reports` (3 sections), poll `GET /api/tasks/{id}` every 10s, verify DB row + files + content signatures, then kill the server. Budget ~7 min for 3 sections (2026-09-09 run: 6.3 min, report id=1 in `reports.db`).
- Test suite: `.venv/bin/python -m pytest tests/ -q` — 131 tests, hermetic (fake worker/probe patched into `app`, tmp DB/out_dir; no LLM/network). CI runs the suite + compileall via `.github/workflows/ci.yml`.
- Docker: `docker compose build && docker compose up -d` — LLM reached via `host.docker.internal:8888` (`extra_hosts: host-gateway`); reports+db persisted in `./reports`.
- Cheap sanity: import package, test `extract_json`, `fallback_outline` (n=3..8), `normalize_outline` contract, `html_to_text`, `Settings` + `get_llm` thinking flag, `build_report_graph(s)`, and `make_research_tools(registry, settings)` (positional-name `@tool`) — all must pass before any e2e run. Also cheap-check the renderer: `_md_link` escaping, `_inject_heading_ids` (valid `id` attrs, dedupe suffixes, no `</2>`), and that `markdown_to_html` output's TOC `#anchor`s all resolve to ids.
- `flake8`/`black` are NOT installed in `.venv`; `python -m py_compile` is the available static gate.
- Output lands in `reports/` (or `--out`): `<timestamp>-<slug>.md` (+ `.html` unless `--no-html`). Every run also inserts a row into `reports.db` (SQLite, WAL); the FastAPI library (`app.py` + `index.html`) reads the same files/DB.
- Web UI: single-file `index.html` (hand-rolled CSS, no CDN — works offline), served at `GET /`. Concurrency: `REPORT_MAX_CONCURRENT_RUNS` (default 2) semaphore + `REPORT_MAX_QUEUED_RUNS` (default 8) queue → `429` beyond that.
