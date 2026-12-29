# Implementation Plan: Move Human Review to Final Review Gate

> Historical implementation plan (pre-refactor baseline). Statements labeled "current" below describe the pre-implementation state; current shipped behavior is documented in README.md and AGENTS.md.

## 1. Goal and scope

Move the optional interactive `human_review` node so it runs after the bounded evaluator/revision loop and immediately before `compile_report`. The reviewer will see the evaluated report state (summary, evaluation score/issues/flags, revision rounds, claim audit summary, and sections) and make the final approve/edit/reject decision before files and the database row are produced.

Current verified interactive order in `report_agent/graph.py` is `write_section -> human_review -> synthesize_summary -> evaluate_report -> bounded revise loop -> compile_report -> persist_report`. The target interactive order is `write_section -> synthesize_summary -> evaluate_report -> bounded revise loop -> human_review -> compile_report -> persist_report`. Non-interactive runs keep the existing order without `human_review`.

Scope:

1. Move `human_review` in the interactive graph and route the evaluator/revision loop into it.
2. Expand the interrupt payload so reviewers see summary, evaluation, revision rounds, compact claim audit details, and sections.
3. Keep approve/edit/reject behavior. On approve with no edits, go straight to compile. On reviewer edits, apply edits, regenerate the summary, rerun evaluation/claim audit, skip any further automatic revision, then compile and persist.
4. Synchronize CLI, API, UI phase names/displays, review dialog labels, config comments, report footer, README, `plan.md`, and `AGENTS.md`.
5. Update and add hermetic tests for topology, routing, resume behavior, payloads, CLI/API/UI-facing state, and non-interactive regression.

Out of scope:

1. No SQLite schema change. `review_metadata`, `report_evaluation`, `claim_audit`, and related fields already persist as JSON/text.
2. No new LLM prompts, model settings, environment variables, dependencies, or answer-rubric math.
3. No changes to research, outline, retrieval packets, citation verification, semantic verification, summary word budgets, HTML sanitization, auth, CORS, SSRF checks, queueing, or task TTL behavior.
4. No draft-review gate remains after this change; direction 1 replaces it with the final review gate.
5. No scheduler, cron, systemd, or timer changes.

## 2. Assumptions and starting inputs

Workspace root: `/home/sub2030/local_projects/report-build-agent`.

Files inspected before planning: `README.md`, `plan.md`, `AGENTS.md`, `SYSTEM.md`, `report_agent/graph.py`, `report_agent/nodes.py`, `report_agent/state.py`, `report_agent/config.py`, `report_agent/cli.py`, `report_agent/report.py`, `app.py`, `index.html`, `.env.example`, `tests/test_hitl.py`, `tests/test_evaluator.py`, `tests/test_api.py`, `tests/test_retrieval.py`, `tests/test_summary.py`, `tests/test_budget.py`. No `docs/` directory existed; `docs/PLAN.md` is created for this plan only.

Verified facts the plan depends on:

1. `build_report_graph(settings, interactive=True)` currently adds `human_review` between `write_section` and `synthesize_summary`. `route_after_review` returns `END` on rejection and `synthesize_summary` otherwise.
2. `route_after_evaluation` currently returns `revise_sections` when `report_evaluation` requires revision, flags exist, and `revision_rounds < EVALUATOR_MAX_REVISION_ROUNDS`; otherwise it returns `compile_report`.
3. `human_review_node` currently builds an interrupt payload containing only `type`, `message`, `outline`, and `sections`. It records `review_metadata` fields `action`, `feedback`, `edited_indices`, `approved`, `rejected`, and `timestamp`. Edits replace section bodies by index and mark edited sections `human_edited` and `human_reviewed`; a reviewer edit path marks all returned sections `human_reviewed`.
4. `evaluate_report_node` protects only sections with `human_edited` from automatic revision flags unless `REPORT_REVISE_HUMAN_EDITS=true`. Default settings are `REPORT_ENABLE_EVALUATOR=true`, `EVALUATOR_MIN_SCORE=7.0`, `EVALUATOR_MAX_REVISION_ROUNDS=2`, `EVALUATOR_MAX_SECTIONS_TO_REVISE=3`, and `REPORT_REVISE_HUMAN_EDITS=false`.
5. `compile_report_node` reuses an existing `claim_audit` when it contains metrics and a semantic-verification entry; otherwise it recomputes the audit. It then refreshes the deterministic evaluation score/rubric from the audit and final diagnostics. This is why reviewer edits must rerun evaluation/audit before compile rather than relying on compile alone.
6. `app.py` defines `PHASES` including `retrieval`, `evaluate`, and `revise`; `index.html` `PHASES_BASE` and `PHASES_INTER` omit `retrieval`, `evaluate`, and `revise`, so UI step rendering is currently out of sync.
7. CLI interactive labels currently put `human_review` before `synthesize_summary`. The CLI resume helper streams `Command(resume=...)` with `stream_mode="updates"`; API resume uses the same streaming pattern in `_resume_worker`.
8. Current suite has 263 hermetic tests. No live LLM or network calls are required for these test changes.

## 3. Directory layout with paths and purpose

1. `report_agent/graph.py`: move `human_review` edge placement; change conditional routing targets and route signatures; add `final_review_completed` handling so post-review edit refresh skips further auto-revision.
2. `report_agent/nodes.py`: expand `human_review_node` interrupt payload, set final-review state flags, extend review metadata, and preserve edit-by-index validation; document final-review semantics in docstrings.
3. `report_agent/state.py`: add typed state fields `final_review_completed` and `review_refresh_required` to `ReportState`.
4. `report_agent/cli.py`: update interactive phase order/labels; change `_interactive_review` to accept the full interrupt payload and print summary/evaluation/rounds alongside sections; update prompt wording and resume calls.
5. `app.py`: update interactive request description and phase mapping comments; ensure task `review_payload` reflects the expanded interrupt payload; no endpoint shape change is expected beyond payload enrichment.
6. `index.html`: update checkbox/button labels; update `PHASES_BASE`/`PHASES_INTER` arrays; extend review dialog markup/CSS/JS to show summary, evaluation score/issues/flags, revision rounds, compact claim audit details, and editable section textareas.
7. `report_agent/config.py`: update the comment near `interactive_review` to describe final review after evaluation/revisions; no new settings.
8. `report_agent/report.py`: include final-review metadata (stage, score at review, revision rounds at review) in the quality/review footer while preserving existing provenance substrings.
9. `README.md`: update the SOTA design diagram, Key points wording, CLI `--interactive` description, Web app API descriptions, How it works table row for `human_review`, and test count after implementation.
10. `plan.md`: update the ASCII architecture diagram and §9.5 HITL goal/notes to describe final review after the evaluator/revision loop; remove stale v0.3.0 wording that places review before summary.
11. `AGENTS.md`: update the learned pipeline order and notes about review payload/after-review edit refresh.
12. `tests/test_hitl.py`: update graph structure/routing/node tests and add hermetic resume simulations for approve/edit/reject at the final gate.
13. `tests/test_evaluator.py`: update `route_after_evaluation` tests for the interactive flag and `final_review_completed` behavior.
14. `tests/test_api.py`: add coverage for awaiting-review payload enrichment and resume flows after the final gate.
15. `docs/PLAN.md`: this implementation plan.

No change to `schema.sql`; `review_metadata` already exists as JSON text in the reports table.

## 4. Configuration

No new environment variables are introduced. Existing knobs control the new final gate:

1. `REPORT_INTERACTIVE_REVIEW=true` enables interactive mode; CLI `--interactive` and API `interactive=true` also enable it (default `false`).
2. `REPORT_ENABLE_EVALUATOR=true` enables the evaluator; if disabled, evaluation still produces deterministic metrics but route logic sends interactive runs to `human_review` instead of `compile_report`.
3. `EVALUATOR_MIN_SCORE=7.0` sets the revision threshold used by the evaluator loop.
4. `EVALUATOR_MAX_REVISION_ROUNDS=2` bounds the pre-review revision loop.
5. `EVALUATOR_MAX_SECTIONS_TO_REVISE=3` caps flagged sections per revision round.
6. `REPORT_REVISE_HUMAN_EDITS=false` protects reviewer-edited sections from automatic revision; after the final review, all reviewer edits remain protected and no further automatic revision loop is entered.

Concrete example `.env` snippet for final-review operation:

```dotenv
REPORT_INTERACTIVE_REVIEW=true
REPORT_ENABLE_EVALUATOR=true
EVALUATOR_MIN_SCORE=7.0
EVALUATOR_MAX_REVISION_ROUNDS=2
EVALUATOR_MAX_SECTIONS_TO_REVISE=3
REPORT_REVISE_HUMAN_EDITS=false
```

Startup validation rules already enforced by `Settings.__post_init__`: `evaluator_max_revision_rounds` is clamped to at least 0; `evaluator_min_score` is clamped to 0-10; `evaluator_max_sections_to_revise` is clamped to at least 1; `interactive_review` is parsed as a Boolean env flag. API validation remains `ReviewDecision.action` in `approve/edit/reject`; `SectionEdit.index >= 0` and `SectionEdit.body` min length 1. Reviewer edit payloads with invalid indices are ignored and recorded as errors by `human_review_node`, not fatal.

## 5. End-to-end run stages

Non-interactive stages remain unchanged:

1. `research`: ReAct web research and source ledger collection.
2. `plan_outline`: validated outline with per-section retrieval queries.
3. `retrieve_evidence`: parallel per-section retrieval and evidence packets.
4. `write_section` fan-out x N: grounded section drafting in parallel.
5. `synthesize_summary`: executive summary from section digest.
6. `evaluate_report`: deterministic claim/evidence audit plus advisory LLM evaluator flags and unified rubric score.
7. Bounded revision loop: when `needs_revision`, flags exist, and `revision_rounds < EVALUATOR_MAX_REVISION_ROUNDS`, run `revise_sections -> synthesize_summary -> evaluate_report`; otherwise go to compile.
8. `compile_report`: deterministic audit refresh, md/html rendering, quality footer.
9. `persist_report`: best-effort SQLite persistence.

Interactive final-review stages:

1. Stages 1-4 same as non-interactive.
2. `synthesize_summary`.
3. `evaluate_report`.
4. Bounded revision loop: `revise_sections -> synthesize_summary -> evaluate_report`, up to `EVALUATOR_MAX_REVISION_ROUNDS`.
5. `human_review`: interrupt payload includes sections, outline, summary, evaluation score/issues/flags/rounds, revision rounds, and compact claim audit summary. Reviewer chooses approve, edit, or reject.
6. Approve with no applied edits: route to `compile_report -> persist_report -> END` using the already evaluated state.
7. Edit (or approve carrying section edits from the UI): apply edits by index, mark edited sections `human_edited`/`human_reviewed`, set `final_review_completed=true` and `review_refresh_required=true`, route to `synthesize_summary`, then `evaluate_report` to regenerate summary and refresh claim audit/rubric, skip further automatic revision because final review is complete, then `compile_report -> persist_report -> END`.
8. Reject: route to `END` without compiling, writing files, or persisting a report row.
9. Interactive runs with evaluator disabled still reach `human_review` before compile. Empty or missing outline sections continue to short-circuit from retrieval to `synthesize_summary`; the final-review path still applies when interactive.
10. Reviewer edits with invalid or unknown indices are ignored and recorded; if no edits apply, treat as approve/no-refresh and compile the evaluated state.

Important routing rule: `route_after_evaluation` receives `interactive` and checks `final_review_completed` first. Before review it returns `revise_sections` when revision is needed, otherwise `human_review` when interactive or `compile_report` otherwise. After reviewer edits, `final_review_completed=true` forces `compile_report` after the refreshed evaluation, preventing an automatic revision pass after the reviewer's decision.

## 6. Artifact and data design

State additions in `report_agent/state.py`:

1. `final_review_completed: bool`: absent/false before review; set true when reviewer approves or edits; persisted through compile/persist.
2. `review_refresh_required: bool`: absent/false by default; true only when reviewer edits actually applied. `route_after_review` uses it to send edits to summary refresh; no refresh path applies for approve-only decisions.

Review payload shape returned by `human_review_node` interrupt:

```json
{
  "type": "final_report_review",
  "stage": "final",
  "message": "Final review: evaluated report ready. Review the summary, quality evaluation, and sections, then approve, edit, or reject.",
  "outline": {"report_title": "Example", "sections": []},
  "sections": [{"heading": "1. Background", "body": "...", "index": 0}],
  "summary": "Executive summary text.",
  "report_evaluation": {
    "score": 7.1,
    "min_score": 7.0,
    "llm_score": 8.0,
    "status": "llm",
    "issues": [],
    "revise_sections": [],
    "needs_revision": false,
    "revision_rounds": 0,
    "metrics": {},
    "rubric": {}
  },
  "revision_rounds": 0,
  "claim_audit_summary": {
    "metrics": {},
    "issues": [],
    "issue_count": 0,
    "semantic_status": "llm"
  }
}
```

`claim_audit_summary` is intentionally compact (metrics, capped issue strings, total `issue_count`, semantic verification status); full claim lists remain in persisted `claim_audit` and are not shipped in the review payload.

`review_metadata` remains persisted in existing `review_metadata` JSON and gains optional final-review fields: `stage` set to `"final"`, `evaluation_score_at_review`, and `revision_rounds_at_review`. Existing fields (`action`, `feedback`, `edited_indices`, `approved`, `rejected`, `timestamp`) remain unchanged. Report footer rendering keeps existing provenance text and appends final-review details when present.

Persisted report schema and file formats do not change: markdown/html files, filenames, SQLite columns, `claim_audit`, `report_evaluation`, `revision_rounds`, `retrieval_trace`, `settings_snapshot`, `review_metadata`, and token usage retain their current representations. The evaluation harness recomputation remains unchanged.

## 7. Reuse notes for existing modules and prompts

1. Reuse existing nodes unchanged in behavior: `synthesize_summary_node`, `evaluate_report_node`, `revise_report_sections_node`, `compile_report_node`, `persist_report_node`.
2. Reuse existing prompt templates in `report_agent/prompts.py`; no evaluator/revision/summary prompt changes are needed because reviewer edits flow through the existing summary/evaluator nodes.
3. Reuse existing routing helpers `route_after_outline`, `route_after_review`, and `route_after_evaluation`; extend signatures/conditions without creating duplicate routing logic.
4. Reuse existing `Command(resume=...)` streaming patterns in `report_agent/cli.py` (`_resume_and_announce`, `_interactive_review`) and `app.py` (`_worker`, `_resume_worker`).
5. Reuse existing `MemorySaver` checkpointer and graph storage in `app.state.graphs`; review interruption/resume lifetime behavior is unchanged.
6. Reuse existing review dialog markup/CSS in `index.html`; extend fields rather than building a second dialog.
7. Reuse existing `Settings` flags and validation; no new configuration parser.
8. Reuse existing `_claims_audit_with_semantics` via `evaluate_report_node` on post-review edit refresh; compile follows the refreshed audit and refreshes deterministic score/rubric with final diagnostics. Run budget/deadline guards continue to degrade optional semantic verification and revision LLM calls gracefully.
9. Reuse existing report rendering/footer logic and existing evaluator/rubric/harness modules without changing quality weights.

## 8. Scheduling design

Not applicable to this change. There are no recurring jobs, cron entries, systemd timers, install scripts, locks, or new interval sources. Interactive review remains a synchronous LangGraph interrupt/resume operation in CLI and API worker threads. Existing concurrency semaphore, task TTL, queue limits, and API task lifecycle behavior remain unchanged.

## 9. Failure handling and exit codes

1. Reviewer reject: route to `END`; CLI returns exit code 2 with "Report cancelled during human review."; API `_resume_worker` marks the task `failed` with error "Rejected by reviewer"; no report file and no database row are written.
2. Invalid review action: `human_review_node` fails closed, sets `review_rejected=true`, records an error, and routes to `END`; CLI/API behavior matches reject handling.
3. Invalid reviewer edits (bad index, unknown index, malformed entry, whitespace-only body): ignored and recorded in `errors`; if no valid edits apply, route compiles the evaluated state without refresh. Empty or whitespace-only section body is rejected by API validation (`422`) before reaching the node.
4. Reviewer edits accepted: summary regeneration and evaluator rerun use existing fallback paths. LLM failure/invalid JSON degrades evaluation to deterministic scoring; run budget/deadline guards skip optional LLM verification and revisions with recorded errors. Compile still refreshes deterministic rubric score/rubric from final diagnostics.
5. Reviewer edits after evaluation change sections; summary regeneration and evaluator/audit refresh run before compile. No automatic revision pass runs after the final review (`final_review_completed` guard). Compile clears stale `needs_revision`/`revise_sections` metadata after final review and sets `post_review_revision_skipped` when pending revisions were intentionally skipped.
6. Compile/write/persist failures retain existing best-effort behavior: persistence errors are recorded and non-fatal; report compilation errors remain recorded and surfaced through existing task error/status handling.
7. API duplicate review requests still return `409` because status is atomically switched from `awaiting_review` to `queued`; unknown task returns `404`; unavailable graph state returns `409`; request validation errors return `422`.
8. Review state remains in-memory checkpointer; server restart still loses awaiting-review graph state (existing limitation, unchanged).
9. Non-interactive exit codes and behavior remain unchanged.

## 10. Privacy and safety constraints

1. Review payload must not include secrets, API tokens, fallback keys, or `settings_snapshot`. Only report-state data needed for review (sections, outline, summary, evaluation summary, revision rounds, compact claim audit summary) is exposed.
2. Reviewer feedback remains optional plain text, displayed/logged as existing truncated text; no full bodies are added to server logs beyond existing node progress logs.
3. Reviewer-edited section bodies are treated as untrusted input: applied only with valid integer indices and non-empty API bodies, validated by existing claim/citation verification, rendered through existing markdown/HTML escaping, and sanitized by existing allowlist HTML sanitization.
4. Auth (`REPORT_API_TOKEN`), CORS allowlist (`REPORT_CORS_ORIGINS`), output path containment (`REPORT_OUT_DIR`), download/delete containment, SSRF checks in `web_fetch`, response byte caps, and fetched-content untrusted handling remain unchanged.
5. Reports and review metadata stay local under configured output root and SQLite path. No upload, email, external submission, or new network endpoint is introduced.
6. No new dependencies or broadened logging of prompts/settings/secrets. All existing local model/web caching and budget controls remain intact.

## 11. Testing and acceptance criteria

Tests to update:

1. `tests/test_hitl.py` graph structure: interactive graph has `write_section -> synthesize_summary`, evaluator conditional targets include `revise_sections`, `human_review`, `compile_report`, and `human_review` conditional targets include `END`, `compile_report`, and `synthesize_summary`; non-interactive graph has no `human_review` and retains compile target.
2. `tests/test_hitl.py` `human_review_node`: interrupt payload includes summary, evaluation, revision rounds, and compact claim audit summary; approve sets `final_review_completed` and does not set refresh; edit sets refresh flag and marks edited sections; reject sets rejection; invalid actions fail closed; invalid edits are ignored/recorded; metadata includes final stage and review snapshot fields.
3. `tests/test_hitl.py` route tests: reject -> `END`; approve/no edits -> `compile_report`; refresh edit -> `synthesize_summary`; `route_after_evaluation` interactive/no-revision -> `human_review`, non-interactive -> `compile_report`, disabled evaluator interactive -> `human_review`, and `final_review_completed` -> `compile_report` even if evaluator reports revision flags.
4. `tests/test_hitl.py` hermetic resume simulations with stubbed LLM nodes and real interrupt/resume wiring: approve path shows bounded evaluation/revision loop before human review followed by compile/persist; edit path shows human_review edit -> synthesize_summary -> evaluate_report -> compile_report -> persist_report with no further revise and revision rounds bounded; reject path stops at END without compile/persist.
5. `tests/test_hitl.py` CLI tests: `_interactive_review` receives payload dict containing summary/evaluation and renders them; approve/edit resume streaming announces expected post-review nodes; cancel/reject still returns false.
6. `tests/test_evaluator.py`: route tests updated for `interactive` parameter and `final_review_completed`; graph node presence assertions remain valid.
7. `tests/test_api.py`: fake graph yielding `__interrupt__` with final-review payload sets `status=awaiting_review` and stores summary/evaluation/revision rounds/claim audit summary in `review_payload`; approve resume completes; reject marks task failed; payload is exposed on `GET /api/tasks/{id}`. Existing duplicate-review, validation, auth, queue, and worker settings tests must keep passing.
8. Renderer tests: footer includes final review stage, score at review, revision rounds, edited indices, approved/rejected status, and feedback while retaining existing provenance substrings expected by current tests.
9. Non-interactive regression: existing evaluator/revision/summary/retrieval tests assert old node order and edge targets; no interactive behavior leaks into non-interactive graph.

Acceptance criteria:

1. Interactive approve produces summary + evaluator + bounded revision loop outputs before pausing at `human_review`; resume approve compiles and persists.
2. Interactive edit applies reviewer edits, regenerates summary, reruns evaluation/claim audit/rubric, skips any post-review automatic revision pass, clears stale revision flags when pending revisions were skipped, and compiles/persists with `human_edited` provenance preserved. Approve/edit submissions carrying section edits refresh summary/evaluation; whitespace-only edits are rejected/ignored.
3. Interactive reject writes no report files and no DB row; CLI exit code 2 and API task failure behavior match current reject semantics.
4. `review_payload` contains summary, evaluation score/issues/flags/rounds, revision rounds, compact claim audit summary (metrics, capped issue list, total `issue_count`, semantic status), outline, and sections, with no secrets.
5. API/UI phase labels and UI review dialog display summary/evaluation/revision rounds and sections; UI phase arrays include retrieval/evaluate/review with optional revision mapped to the evaluation phase rather than marked completed when skipped; backend `PHASES` remains consistent.
6. Non-interactive pipeline topology and behavior remain unchanged.
7. `README.md`, `plan.md`, `AGENTS.md`, `report_agent/config.py` comments, and report footer describe the final-review gate consistently; no stale "before summary" wording remains.
8. `.venv/bin/python -m pytest tests/ -q` passes all tests (263 expected); `.venv/bin/python -m py_compile` changed Python files passes. Harness smoke check `.venv/bin/python -m report_agent.evaluation --db reports.db --compact` remains green if saved-report fixtures are present, with no rubric-weight changes.

## 12. Phased implementation milestones

Phase 1: Core graph/state/node changes. Update `report_agent/state.py`, `report_agent/graph.py`, and `report_agent/nodes.py`; adjust route helpers and extend tests in `tests/test_hitl.py` and `tests/test_evaluator.py`.

Phase 2: CLI and API payload/phase synchronization. Update `report_agent/cli.py`, `app.py`, and `tests/test_hitl.py`/`tests/test_api.py` for final-review payload display, resume ordering, and phase labels.

Phase 3: UI synchronization. Update `index.html` review dialog markup/CSS/JS, labels, and `PHASES_BASE`/`PHASES_INTER`; verify dialog rendering and phase paint behavior.

Phase 4: Documentation and footer alignment. Update `report_agent/report.py`, `report_agent/config.py` comment, `README.md`, `plan.md`, and `AGENTS.md`; confirm diagrams and CLI/API descriptions match final-review order.

Phase 5: Verification. Run full hermetic test suite, `py_compile` on changed Python files, harness smoke check if applicable, and inspect compiled graph edges/topology for interactive and non-interactive graphs.

## 13. Open decisions before implementation

All open decisions have been resolved; no unresolved decisions remain.

Resolved choices:

1. Final-review edit refresh: option A (full refresh). Reviewer edits regenerate the summary and rerun evaluator/claim audit/rubric before compile, then skip further automatic revision after review.
2. Review dialog scope: option A. Display summary, evaluation score/issues/flags/revision rounds, compact claim audit metrics/issues/semantic status, and editable sections. Full claim lists are not included in the review payload.
3. Review metadata additions: option A. Persisted `review_metadata` adds `stage: "final"`, `evaluation_score_at_review`, and `revision_rounds_at_review`.
4. Reviewer edit capability at final gate: option A. Approve/edit/reject remain available, including editable section textareas in the UI.
5. Reject timing/cost: option A accepted. Rejection occurs after evaluation/revisions, so evaluation/revision tokens are consumed before cancellation.
