# Implementation Plan: Split report_agent/nodes.py into Maintainable Concern-Grouped Modules

> Historical implementation plan (completed refactor baseline). Pre-implementation measurements below (nodes.py 1,781 lines, 263-test suite) describe the baseline captured during planning; current shipped layout and test count (290 hermetic tests) are documented in README.md, plan.md, and AGENTS.md. Phases 1-7 landed as local commits, Phase 8 synchronized documentation, Phase 9 verification passed, and follow-up fixes addressed compile diagnostics checkpoint consistency, HTML rendering failure diagnostics, config bounds and CLI override validation, budgeted rescue material, summary digest tight-budget coverage, concrete fallback exception classification, degraded report status, semantic verifier shared LLM helper routing, CSP meta/header hardening, non-finite structured scores/bool flags, fail-closed non-object review resumes, review queue cap enforcement, residual helper reuse, and dead-code gate regression tests.

Selected decisions: all open decisions have been resolved to the recommended option A, recorded in section 13. Sections 3, 6, 9, and 12 reflect these selections: thin nodes.py facade retained, LLM invocation helpers in stage_utils.py, claim-audit helper in citations.py with semantic orchestration in verification.py, test patch targets migrated to owning concern modules, __all__-aware dead-code gate, and one local commit per milestone phase.

## 1. Goal and scope

Split report_agent/nodes.py into focused concern-grouped modules, remove duplicated helper logic across the source tree, and keep the pipeline topology, persisted artifacts, public node names, and runtime behavior unchanged.

Scope:

1. Extract node implementations into concern-grouped modules while keeping nodes.py as a thin compatibility facade that re-exports existing node/helper names used by graph.py and tests.
2. Consolidate verified duplicated logic: zero-usage dict initialization, section word-budget tolerance bounds, claim-audit keyword mapping plus executive-summary pseudo-section handling, repeated LLM invocation pairs, and repeated state accessors.
3. Preserve existing reusable helper modules: outline.py, retrieval_helpers.py, summary_helpers.py, writing_helpers.py, usage.py, headings.py, text_filter.py, phases.py, rubric.py, llm.py, citations.py, verification.py, report.py, persistence.py, prompts.py, state.py, and config.py.
4. Migrate test monkeypatch targets from report_agent.nodes to the owning concern module while keeping facade compatibility assertions.
5. Preserve interactive and non-interactive graph topology, route helpers, human-review approve/edit/reject behavior, retrieval trace format, evaluation rubric, summary fallback, and persistence schema.
6. Keep the AST dead-code/unused-import gate meaningful for the facade by teaching scripts/check_dead_code.py to recognize explicit `__all__` re-exports.

Assessment of concern-grouped option (Decision 2 resolved to option B):

1. The refactor now uses five concern-grouped modules plus stage_utils.py instead of nine per-stage modules plus stage_utils.py: research_outline.py, retrieval_drafting.py, summary_review.py, evaluation_revision.py, and compile_persist.py.
2. Runtime graph topology, route targets, fallback paths, persisted artifacts, facade exports, and observable behavior do not change; only source ownership and test patch targets change.
3. Test patch migration is consolidated: tests that patched report_agent.nodes.get_llm_with_fallback now target one of research_outline.py, retrieval_drafting.py, summary_review.py, or evaluation_revision.py according to the owning concern; render/write patches target compile_persist.py; interrupt patches target summary_review.py; web search/fetch patches target retrieval_drafting.py.
4. Shared helper consolidation remains unchanged in scope and contract: zero_usage(), section word-boundary helper, verify_claims_for_settings(), state accessors, and stage_utils LLM invocation helpers still remove the verified duplication inventory.
5. Tradeoff accepted: grouped modules are larger (roughly 300-500 lines per concern module) than per-stage modules, but file count and patch-surface complexity are lower; if a concern module grows beyond roughly 600 lines during implementation, split it within the same concern boundary in a follow-up commit rather than reintroducing duplicate helpers.

Out of scope:

1. No graph topology change, node addition, node removal, or route-target change.
2. No prompt wording change, no untrusted-data rule change, no model/settings default change, no rubric-weight change.
3. No SQLite schema/migration, file naming, markdown/HTML rendering, API endpoint shape, UI change, CLI exit-code change, or scheduler change.
4. No dependency additions or version changes; no new environment variables; no secret-handling change.
5. No runtime optimization or behavior rewrite; refactor commits must preserve current observable outputs and diagnostics.

## 2. Assumptions and starting inputs

Workspace root: /home/sub2030/local_projects/report-build-agent.

Requested target file: report_agent/nodes.py. Files inspected before planning: report_agent/nodes.py, report_agent/graph.py, report_agent/state.py, report_agent/config.py, report_agent/usage.py, report_agent/phases.py, report_agent/rubric.py, report_agent/citations.py, report_agent/verification.py, report_agent/evaluation.py, report_agent/llm.py, report_agent/report.py, report_agent/persistence.py, report_agent/outline.py, report_agent/retrieval_helpers.py, report_agent/summary_helpers.py, report_agent/writing_helpers.py, report_agent/prompts.py, tests/test_hitl.py, tests/test_evaluator.py, tests/test_retrieval.py, tests/test_summary.py, tests/test_budget.py, tests/test_critic.py, tests/test_config.py, tests/test_research.py, tests/test_claims.py, tests/test_report.py, tests/test_snapshot.py, tests/test_verification.py, scripts/check_dead_code.py, .github/workflows/ci.yml, docs/PLAN.md, README.md, plan.md, and AGENTS.md.

Prerequisite assessment before writing this plan:

1. Before refactor, nodes.py was 1,781 lines and contained 24 top-level function definitions; it was the largest Python source file in the workspace (comparison: llm.py 836 lines, app.py 800 lines).
2. At planning baseline the suite was 263 hermetic tests and passed; after the refactor and follow-up validation fixes the current suite is 290 hermetic tests and passes; the tree is clean; the AST dead-code check passes. There is no functional failure requiring an immediate split.
3. Splitting is therefore not required to preserve runtime correctness, but it is justified and recommended for the maintainability goal because nodes.py still mixes research, outline, retrieval, writing, review, summary, evaluation, revision, compilation, and persistence logic plus shared helpers.
4. No blocking prerequisite exists for generating this refactor plan; helper extraction for outline/retrieval/summary/writing text already exists in separate modules, and graph topology is verified below.

Verified facts:

1. Current node ownership in nodes.py is: `_say`, `_note`, `_run_budget_status`, `_claims_audit_with_semantics`, `_critic_maybe_retry`, `research_node`, `plan_outline_node`, `retrieve_evidence_node`, `write_section_node`, `_review_claim_audit_summary`, `human_review_node`, `_summary_validation_issues`, `_summary_retry_prompt`, `synthesize_summary_node`, `_deterministic_evaluation`, `_format_audit_summary`, `_parse_evaluator_response`, `evaluate_report_node`, `_validate_revised_body`, `revise_report_sections_node`, `compile_report_node`, `_split_output_paths`, `_settings_snapshot`, and `persist_report_node`.
2. Verified graph edges for build_report_graph(Settings(), interactive=False): START -> research -> plan_outline -> retrieve_evidence -> conditional write_section/synthesize_summary; write_section -> synthesize_summary -> evaluate_report -> conditional revise_sections/compile_report; revise_sections -> synthesize_summary; compile_report -> persist_report -> END.
3. Verified graph edges for build_report_graph(Settings(), interactive=True): same non-interactive edges plus evaluate_report -> human_review, human_review -> conditional synthesize_summary/compile_report/END, and evaluation targets revise_sections/human_review/compile_report.
4. Verified route branches: route_after_outline returns write_section fan-out Send tasks or synthesize_summary for empty sections; route_after_evaluation returns compile_report when final_review_completed is true, human_review interactive or compile_report when evaluator is disabled, revise_sections when needs_revision and targets exist and rounds remain below the cap, otherwise human_review interactive or compile_report; route_after_review returns END for review_rejected, synthesize_summary for review_refresh_required, otherwise compile_report.
5. Verified fallback paths: fallback_outline covers outline LLM failure/budget skip; deterministic summary fallback covers summary LLM failure/budget skip; disabled/budget-skipped semantic verification degrades to deterministic audit; evaluator disabled/fallback/caps produce deterministic evaluation; revision skips LLM when budget/deadline reasons exist; compile recomputes audit/evaluation diagnostics and clears stale post-review revision flags; persist_report returns empty state when REPORT_DB_PATH is empty and records non-fatal errors on failure.
6. Verified duplication inventory: the zero-usage literal appears at nodes.py lines 140, 280, 419, 713, 1003, 1245, 1452, and 1603 and verification.py line 269; section tolerance formulas appear at nodes.py lines 240-241, 1427-1428, and rubric.py lines 41-42; claim-audit keyword mapping plus Executive Summary pseudo-section construction appears in nodes.py lines 128-139 and 968-975 and evaluation.py lines 168-181; order_sections(state.get("sections") or []) appears at six nodes.py sites; revision-round extraction appears four times; brief truncation appears three times; repeated SystemMessage/HumanMessage invocation plus usage extraction blocks occur across research distillation, outline, writing/critic, summary/retry, evaluator, and revision nodes.
7. Verified test coupling: tests contain 103 references matching report_agent.nodes or nodes.* across 12 test files (test_hitl.py 23, test_evaluator.py 21, test_retrieval.py 15, test_budget.py 12, test_summary.py 12, test_critic.py 11, test_config.py 3, test_research.py 2, test_claims.py 1, test_report.py 1, test_snapshot.py 1, test_verification.py 1). graph.py imports node functions and _run_budget_status from report_agent.nodes.
8. Verified helper modules already exist and are reused by nodes.py: outline.py provides fallback_outline/normalize_outline and outline models; retrieval_helpers.py provides section queries/ranking/build_section_packets; summary_helpers.py provides summary digest/salient selection/fallback; writing_helpers.py provides fence/heading cleanup and fallback_section_body; usage.py provides usage_of/add_usage/merge_usage; headings.py provides heading normalization; text_filter.py provides boilerplate filtering; phases.py provides phase metadata; rubric.py provides compute_rubric/metrics/word compliance.

## 3. Directory layout with paths and purpose

1. report_agent/stage_utils.py (new): shared concern-module infrastructure only: progress printing, error appending, run budget/deadline status, ordered-section accessor, revision-round accessor, brief excerpt accessor, and LLM invocation helpers that accept the concern module's factory function so monkeypatching remains effective.
2. report_agent/research_outline.py (new): research_node with partial-research distillation helper plus plan_outline_node; imports prompts, make_research_tools, SourceRegistry, llm factory/content_text, outline.py fallback_outline/normalize_outline, extract_json, usage helpers, and stage_utils.
3. report_agent/retrieval_drafting.py (new): retrieve_evidence_node with per-section process helper, write_section_node, and _critic_maybe_retry; imports retrieval_helpers, citations registry/canonicalization/validate_citations, web search/fetch module-level names, writing_helpers, prompts, llm factory/content_text, rubric word-bounds helper, usage helpers, and stage_utils.
4. report_agent/summary_review.py (new): _review_claim_audit_summary, human_review_node, _summary_validation_issues, _summary_retry_prompt, and synthesize_summary_node; imports summary_helpers, prompts, llm factory/content_text, shared claim-audit helper, interrupt from langgraph.types, order_sections, datetime, usage helpers, and stage_utils.
5. report_agent/evaluation_revision.py (new): _deterministic_evaluation, _format_audit_summary, _parse_evaluator_response, evaluate_report_node, _validate_revised_body, and revise_report_sections_node; imports rubric, citations, prompts, llm factory/content_text, shared claim-audit helper, usage helpers, and stage_utils.
6. report_agent/compile_persist.py (new): compile_report_node, persist_report_node, _split_output_paths, and _settings_snapshot; imports report render/write helpers, shared claim-audit helper, deterministic evaluation helper from evaluation_revision.py, rubric, persistence ReportStore, report_title, JSON/path/datetime helpers, and stage_utils.
7. report_agent/nodes.py (rewritten thin facade): imports and re-exports node functions and compatibility helpers needed by graph.py, cli/API paths, and tests; declares explicit `__all__`; contains no concern-module implementation bodies.
8. report_agent/usage.py: add zero_usage() alongside existing usage_of/add_usage/merge_usage.
9. report_agent/rubric.py: add shared section word-boundary helper and reuse it inside section_word_compliance.
10. report_agent/citations.py: add verify_claims_for_settings(...) and the shared claim-audit keyword mapping, including optional Executive Summary pseudo-section handling and preserved empty-summary behavior.
11. report_agent/verification.py: reuse usage.zero_usage() and host semantic claim-audit orchestration without duplicating claim-audit keyword mapping.
12. report_agent/evaluation.py: use the shared claim-audit helper for persisted-report audit recomputation, preserving existing persisted-audit reuse and harness rubric behavior.
13. report_agent/graph.py: unchanged topology; imports remain from nodes.py facade.
14. scripts/check_dead_code.py: teach the AST gate to treat names listed in a module's `__all__` as intentional re-exports, so the nodes.py facade is checked without false unused-import failures.
15. tests/test_nodes_facade.py (new): regression tests asserting nodes.py still exports every compatibility name required by graph.py and existing test imports and that no concern-module logic is reintroduced into nodes.py.
16. Existing test files listed in section 11 receive patch-target updates only where they currently patch report_agent.nodes directly.
17. README.md, plan.md, and AGENTS.md: proposed module-map, test-count, and learned-context updates listed in milestones; not edited during this plan-only turn.

## 4. Configuration

No new environment variables, config fields, or startup validators are introduced. Existing Settings fields and validation rules in report_agent/config.py remain authoritative and unchanged. Relevant existing knobs reused by the refactor:

1. REPORT_ENABLE_CLAIM_AUDIT=true; CITATION_MIN_COVERAGE=0.6; REQUIRE_SOURCE_EVIDENCE=true; EVIDENCE_MIN_OVERLAP=0.35; EVIDENCE_MIN_COVERAGE=0.4.
2. REPORT_ENABLE_SEMANTIC_VERIFICATION=true; SEMANTIC_VERIFICATION_MAX_TOKENS=12288; SEMANTIC_VERIFICATION_MAX_CLAIMS=25; SEMANTIC_VERIFICATION_EVIDENCE_CHAR_BUDGET=12000.
3. RUN_TOKEN_BUDGET=500000; RUN_DEADLINE_S=2400; RESEARCH_MAX_STEPS=48; BRIEF_CHAR_BUDGET=4500.
4. REPORT_TARGET_SECTIONS=5; REPORT_MIN_SECTIONS=3; REPORT_MAX_SECTIONS=8; SUMMARY_WORD_MIN=150; SUMMARY_WORD_MAX=250; SECTION_WORD_MIN=350; SECTION_WORD_MAX=600.
5. SECTION_RETRIEVAL_ENABLED=true; SECTION_RETRIEVAL_QUERIES=3; SECTION_RETRIEVAL_FETCH_TOP=3; SECTION_RETRIEVAL_MAX_PARALLEL=4; SECTION_PACKET_CHAR_BUDGET=9000; SECTION_PACKET_SOURCE_LIMIT=8; SECTION_PACKET_QUOTES_PER_SOURCE=3.
6. REPORT_ENABLE_CRITIC=false; CRITIC_MIN_SCORE=5.0; REPORT_ENABLE_EVALUATOR=true; EVALUATOR_MIN_SCORE=7.0; EVALUATOR_MAX_REVISION_ROUNDS=2; EVALUATOR_MAX_SECTIONS_TO_REVISE=3; REPORT_REVISE_HUMAN_EDITS=false; REPORT_INTERACTIVE_REVIEW=false.

Concrete example configuration snippet preserving defaults relevant to refactor validation:

```dotenv
REPORT_ENABLE_CLAIM_AUDIT=true
CITATION_MIN_COVERAGE=0.6
REQUIRE_SOURCE_EVIDENCE=true
EVIDENCE_MIN_OVERLAP=0.35
EVIDENCE_MIN_COVERAGE=0.4
REPORT_ENABLE_SEMANTIC_VERIFICATION=true
RUN_TOKEN_BUDGET=500000
RUN_DEADLINE_S=2400
SECTION_WORD_MIN=350
SECTION_WORD_MAX=600
SECTION_RETRIEVAL_ENABLED=true
SECTION_RETRIEVAL_QUERIES=3
SECTION_RETRIEVAL_FETCH_TOP=3
SECTION_RETRIEVAL_MAX_PARALLEL=4
SECTION_PACKET_CHAR_BUDGET=9000
REPORT_ENABLE_EVALUATOR=true
EVALUATOR_MIN_SCORE=7.0
EVALUATOR_MAX_REVISION_ROUNDS=2
EVALUATOR_MAX_SECTIONS_TO_REVISE=3
REPORT_REVISE_HUMAN_EDITS=false
REPORT_INTERACTIVE_REVIEW=false
```

Startup validation rules remain Settings.__post_init__ behavior: coverage thresholds clamp to 0-1; overlap thresholds clamp to 0-1; token budgets clamp to at least 0; deadline clamps to at least 0; max research steps clamps to at least 1; brief/summary-digest budgets clamp to minimum floors; summary word min/max clamp and max >= min; section_words normalize/clamp to a valid pair or fallback (350, 600); retrieval/packet limits clamp to their documented minima; critic/evaluator scores clamp to 0-10; revision rounds clamp to at least 0; sections-to-revise clamps to at least 1; interactive/review flags parse as Boolean env flags. Refactor must not add import-time configuration reads beyond existing Settings construction.

## 5. End-to-end run stages

Current runtime stages remain unchanged; verified graph edges are listed in section 2.

1. START -> research: ReAct research agent collects sources and brief; failures degrade to distilled/raw brief fallback; budget/deadline checks stop or skip optional distillation.
2. research -> plan_outline: validated outline with section queries; budget/deadline skip or LLM failure falls back to fallback_outline.
3. plan_outline -> retrieve_evidence: parallel section queries and fetches enrich the source ledger, then build budgeted packets and retrieval_trace; failures are recorded, never fatal; empty outline sections route to synthesize_summary.
4. retrieve_evidence -> conditional route_after_outline -> write_section fan-out (one Send task per section) or synthesize_summary when sections are empty; parallel semaphore cap remains optional.
5. write_section -> synthesize_summary: each section draft is cleaned, optionally critic-retried, and fallback_section_body is used when too short; sections merge by index.
6. synthesize_summary -> evaluate_report: summary digest generated from full sections; summary LLM failure/budget skip uses deterministic fallback; validation retry preserves word-budget/grounding gates.
7. evaluate_report conditional route_after_evaluation: final_review_completed forces compile_report; disabled evaluator routes to human_review interactive or compile_report otherwise; needs_revision with targets and rounds below cap routes to revise_sections; otherwise human_review interactive or compile_report.
8. revise_sections -> synthesize_summary loop: flagged sections revised under evaluator_max_sections_to_revise and revision-round cap; human-edited sections protected unless REPORT_REVISE_HUMAN_EDITS=true; budget/deadline skip keeps drafted sections.
9. Interactive human_review conditional route_after_review: reject -> END without files/DB; review_refresh_required -> synthesize_summary (edits refresh summary/evaluation, then final_review_completed forces compile); approve/no edits -> compile_report.
10. compile_report -> persist_report -> END: compile refreshes audit/evaluation diagnostics, renders markdown/html with existing footer metadata, clears stale revision flags after final review; persist stores best-effort SQLite row or returns empty when persistence disabled.

Refactor execution order (planning stages, not runtime graph changes):

1. Consolidate shared helpers and update existing call sites without changing outputs.
2. Extract research and outline planning into research_outline.py; make nodes.py facade re-export research_node and plan_outline_node.
3. Extract retrieval, section writing, and critic retry into retrieval_drafting.py; migrate corresponding test patch targets.
4. Extract summary synthesis and final review into summary_review.py; migrate corresponding test patch targets.
5. Extract evaluation/revision into evaluation_revision.py; migrate evaluator/revision test patch targets.
6. Extract compile/persistence into compile_persist.py; migrate compile/render/persist test patch targets.
7. Reduce nodes.py to pure facade imports/`__all__`, update the dead-code gate for re-exports, and add facade tests.
8. Update root documentation module maps and test counts in a separate docs milestone.
9. Run full verification gates listed in section 11.

Important invariant: splitting modules must not change the compiled graph edge set, route-helper return targets, fallback ordering, diagnostics text semantics expected by tests, or persisted record fields.

## 6. Artifact and data design

Module ownership map:

1. research_outline.py owns research_node, the partial-research distillation helper, and plan_outline_node.
2. retrieval_drafting.py owns retrieve_evidence_node, its section-processing helper, write_section_node, and _critic_maybe_retry.
3. summary_review.py owns _review_claim_audit_summary, human_review_node, _summary_validation_issues, _summary_retry_prompt, and synthesize_summary_node.
4. evaluation_revision.py owns evaluate_report_node, revise_report_sections_node, _deterministic_evaluation, _format_audit_summary, _parse_evaluator_response, and _validate_revised_body.
5. compile_persist.py owns compile_report_node, persist_report_node, _split_output_paths, and _settings_snapshot; it imports _deterministic_evaluation from evaluation_revision.py one-way.
6. stage_utils.py owns _say, _note, _run_budget_status, ordered_sections(state), revision_rounds(state), brief_excerpt(state, settings), node LLM factory/invocation helpers, and shared diagnostic helpers.
7. Semantic claim-audit orchestration helper (currently `_claims_audit_with_semantics`) lives in verification.py and is imported one-way by evaluation_revision.py and compile_persist.py without duplicating claim-audit keyword mapping.

nodes.py facade exports at minimum: research_node, plan_outline_node, retrieve_evidence_node, write_section_node, human_review_node, synthesize_summary_node, evaluate_report_node, revise_report_sections_node, compile_report_node, persist_report_node, _run_budget_status, _critic_maybe_retry, _settings_snapshot, _split_output_paths, fallback_outline, normalize_outline, build_section_packets, _select_salient_sentences, _strip_leading_section_heading, _clean_section_body. Existing tests also import human_review_node, _critic_maybe_retry, _clean_section_body, _strip_leading_section_heading, _settings_snapshot, fallback_outline, normalize_outline, and _select_salient_sentences from nodes.py; graph.py imports all node functions plus _run_budget_status. Facade must preserve these names exactly.

Shared helper contracts:

1. usage.zero_usage() returns fresh {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}; replace all eight nodes.py literals and verification.py literal without altering accumulator behavior.
2. rubric section word-boundary helper computes (max(1, int(word_min * 0.8)), max(min_word_bound, int(word_max * 1.2))) once; section_word_compliance, _critic_maybe_retry, and _validate_revised_body reuse it.
3. Claim-audit helper contract: verify_claims_for_settings(sections, sources, settings, *, summary="", include_summary=False) in citations.py centralizes min_coverage, require_source_evidence, min_overlap, min_evidence_coverage mapping and Executive Summary pseudo-section insertion; semantic orchestration stays in verification.py. The audit helper appends a nonempty summary as current behavior does; summary validation can include even an empty pseudo-section to preserve current metrics semantics; evaluation.py uses the same helper and keeps persisted-audit reuse precedence.
4. stage_utils ordered_sections(state) returns order_sections(state.get("sections") or []); revision_rounds(state) returns int(state.get("revision_rounds") or 0); brief_excerpt(state, settings) returns (state.get("research_brief") or "")[:settings.brief_char_budget]; use these instead of repeated inline expressions.
5. stage_utils LLM helpers accept the owning concern module's factory function and support optional usage accumulator, returning content_text(resp) after adding usage; concern modules import get_llm_with_fallback and pass their module attribute so tests patching concern_module.get_llm_with_fallback intercept calls. Critic retry uses the already-constructed llm with the same invocation helper.

Persisted artifacts do not change: SQLite reports table columns and JSON/text fields claim_audit, report_evaluation, revision_rounds, retrieval_trace, settings_snapshot, review_metadata, token usage, model, markdown/html files, collision-safe filenames, and review payload compact audit shape remain identical. No migrations and no report regeneration are required.

## 7. Reuse notes for existing modules and prompts

1. Reuse outline.py unchanged for fallback_outline/normalize_outline and OutlineSpec/OutlineSectionSpec validation; research_outline.py imports them rather than reimplementing outline parsing.
2. Reuse retrieval_helpers.py unchanged for section query expansion, keyword building, source authority/freshness ranking, deduplication, and build_section_packets; retrieval_drafting.py keeps only retrieval orchestration and trace assembly.
3. Reuse summary_helpers.py unchanged for _build_summary_digest, _select_salient_sentences, and _deterministic_summary_fallback; summary_review.py and evaluation_revision.py import them.
4. Reuse writing_helpers.py unchanged for _clean_section_body, _strip_leading_section_heading, and fallback_section_body; retrieval_drafting.py and evaluation_revision.py import them.
5. Reuse usage.py usage_of/add_usage/merge_usage and add zero_usage() there instead of duplicating dictionaries.
6. Reuse headings.py normalization/anchor helpers and text_filter.py web boilerplate regex; no duplication into concern modules.
7. Reuse rubric.py compute_rubric, heading_metrics, section_word_compliance, and source_metrics; add the shared word-boundary helper there and reuse it from retrieval_drafting.py and evaluation_revision.py.
8. Reuse citations.verify_claims and verification.verify_claims_semantically; centralize Settings keyword mapping and Executive Summary audit pseudo-section handling in citations.py and verification.py, and preserve semantic degradation and budget-skip behavior.
9. Reuse llm.get_llm_with_fallback and llm.content_text; do not duplicate cache/fallback wrapper logic in concern modules.
10. Reuse prompts.py prompts unchanged; every *_SYSTEM prompt retains the untrusted-data rule. tests/test_prompts.py must continue passing.
11. Reuse report.py render_markdown/write_report_files/order_sections/report_title and persistence.py ReportStore; compile_persist.py keeps existing footer and persistence semantics.
12. Reuse phases.py canonical phase metadata; do not duplicate phase labels inside concern modules or graph helpers.
13. Reuse graph.py route helpers and graph wiring unchanged; graph tests may patch graph_mod node attributes as before.
14. Preserve default test hermeticity patterns: conftest clears LLM/web caches and disables semantic verification; concern modules must remain importable without changing Settings defaults.

## 8. Scheduling design

Not applicable to this refactor. No recurring jobs, cron entries, systemd timers, install scripts, interval sources, locks, or timeout behavior are introduced. Existing API worker queue/concurrency semaphore, task TTL pruning, and review-resume lifetime behavior remain unchanged. Existing GitHub Actions workflow .github/workflows/ci.yml remains push/pull-request triggered; no scheduled workflow is added. Refactor commits are ordinary local git commits executed manually during implementation.

## 9. Failure handling and exit codes

1. Import failure or circular import blocks startup and CI immediately; concern modules must import only existing helper modules and stage_utils, compile_persist may import deterministic evaluation from evaluation_revision one-way, evaluation_revision and compile_persist import semantic audit orchestration from verification.py one-way, and no concern module may import nodes.py; nodes.py imports concern modules one-way.
2. Existing runtime degradation remains preserved: each node catches LLM/network failures and records diagnostics in state["errors"]; research brief rescue, outline fallback, deterministic summary fallback, deterministic evaluation fallback, semantic verifier degradation, revision skip under budget/deadline, and best-effort persistence all remain behaviorally unchanged.
3. Facade re-export: graph.py and external callers importing node names from report_agent.nodes continue resolving through nodes.py facade; missing facade export is a hard import failure caught by tests/test_nodes_facade.py and CI.
4. Test patch mismatch: if a test patches report_agent.nodes.get_llm_with_fallback while a concern module calls its own imported factory, the fake is bypassed; migrating patch targets in the same milestone as extraction and running the affected tests prevents silent mock bypass.
5. CI exit codes: pytest returns non-zero on failure; compileall returns non-zero on syntax failure; scripts/check_dead_code.py returns non-zero on unused imports; harness smoke returns 0 only when all benchmark topics pass. Refactor must keep all gates green.
6. CLI/API behavior unchanged: interactive rejection exits 2 and writes no files/DB; API duplicate review returns 409; unknown task 404; validation errors 422; persistence failure records non-fatal error; duplicate review requests cannot double-compile.
7. Rollback: implement each milestone as a separate local commit; revert the affected milestone commit if verification fails. No data migration rollback is needed because no persisted schema or artifact changes occur.

## 10. Privacy and safety constraints

1. No secrets, credentials, API keys, fallback keys, or settings_snapshot exposure changes; settings snapshot omission of credential fields remains unchanged.
2. Preserve untrusted-data prompt rule in all *_SYSTEM prompts and preserve fetched-content handling as untrusted input; refactor does not alter prompt templates.
3. Preserve DNS-pinned web fetch, redirect revalidation, byte caps, SSRF checks, and local-only report/database storage; do not touch tools/research.py behavior during module splitting.
4. Review payload remains compact and sanitized: capped claim-audit issue list with issue_count and semantic status; no settings snapshot or secrets included.
5. No upload, email, external submission, new network endpoint, or new dependency; no production secrets in tests or logs.
6. Keep reports/ and report database files out of refactor commits; only source, tests, scripts, and plan/docs files are edited. No broadened logging of prompt bodies or settings values.
7. Preserve HTML sanitization, output path containment, API token/CORS behavior, and rubric/grounding gates; refactor must not weaken quality or security checks.

## 11. Testing and acceptance criteria

Test migrations:

1. tests/test_hitl.py: patch nodes.interrupt -> summary_review.interrupt; patch nodes.get_llm_with_fallback -> evaluation_revision.get_llm_with_fallback for evaluator/revision tests; keep human_review_node import via nodes facade and add direct summary_review coverage; keep graph structure/route/resume assertions unchanged.
2. tests/test_evaluator.py: patch nodes.get_llm_with_fallback -> evaluation_revision.get_llm_with_fallback; patch nodes.render_markdown/write_report_files -> compile_persist.render_markdown/write_report_files; preserve route tests and rubric assertions.
3. tests/test_summary.py: patch nodes.get_llm_with_fallback -> summary_review.get_llm_with_fallback; keep digest/fallback helper imports valid via facade or summary_helpers; preserve summary validation/retry assertions.
4. tests/test_budget.py: patch nodes.get_llm_with_fallback -> owning concern module per tested node (research_outline for outline/research, summary_review for summary, evaluation_revision for evaluator/revision, retrieval_drafting for write_section); assert all budget/deadline fallback messages and skipped stages unchanged.
5. tests/test_critic.py: patch nodes.get_llm_with_fallback -> retrieval_drafting.get_llm_with_fallback; keep _critic_maybe_retry import via facade or retrieval_drafting; preserve retry score/word-budget/citation assertions.
6. tests/test_research.py: patch nodes.get_llm_with_fallback -> research_outline.get_llm_with_fallback; keep research agent/distillation/fallback assertions unchanged.
7. tests/test_retrieval.py: monkeypatch nodes.search_web_query/fetch_web_page -> retrieval_drafting.search_web_query/fetch_web_page; keep fallback_outline/normalize_outline imports via outline module or facade; keep build_section_packets import via retrieval_helpers or facade; preserve parallel trace/failure assertions.
8. tests/test_config.py: patch nodes.get_llm_with_fallback -> research_outline.get_llm_with_fallback; keep fallback_outline/normalize_outline imports valid.
9. tests/test_claims.py and tests/test_verification.py: patch nodes.render_markdown/write_report_files -> compile_persist.render_markdown/write_report_files; preserve compile/evaluation behavior assertions.
10. tests/test_report.py: import _clean_section_body/_strip_leading_section_heading via writing_helpers or nodes facade; preserve rendering/sanitization tests.
11. tests/test_snapshot.py: import _settings_snapshot via compile_persist or nodes facade; preserve non-secret settings snapshot assertions.
12. tests/test_nodes_facade.py (new): verify every facade export name exists, graph.py imports succeed, and deprecated internal helpers required by existing tests remain callable; verify no concern-module function body logic is reintroduced into nodes.py.

Acceptance criteria:

1. nodes.py facade contains only imports, explicit `__all__`, and minimal compatibility documentation; no duplicated concern-module helper bodies.
2. Shared duplication inventory is eliminated: zero_usage helper used instead of literal dicts; section word bounds helper used instead of repeated formulas; verify_claims_for_settings in citations.py used for concern-module and evaluation audit calls; ordered_sections/revision_rounds/brief_excerpt accessors used instead of repeated inline expressions; LLM invocation pairs routed through stage_utils helpers while preserving usage accounting and patchability.
3. Graph topology is unchanged: compiled interactive/non-interactive edges and conditional targets exactly match the verified edge lists in section 2; route helper behavior is unchanged for disabled evaluator, budget/deadline fallback, revision cap, final-review edit refresh, approve, and reject paths.
4. All original 263 hermetic tests pass after patch-target migrations; four refactor helper/facade tests plus later review-fix regression tests bring the current suite to 290 tests, which also pass; scripts/check_dead_code.py exits 0 without false unused-import failures from facade re-exports; compileall exits 0; harness smoke `.venv/bin/python -m report_agent.evaluation --db reports.db --compact` exits 0 with benchmark topics passing when saved-report fixtures are present.
5. No runtime behavior regressions: report output fields, review payload shape, evaluation rubric trace, retrieval_trace shape, summary fallbacks, persistence record fields, CLI exit behavior, and API status codes remain unchanged.
6. No root documentation edits during planning; after implementation, README.md/plan.md/AGENTS.md module maps and test counts are updated in a dedicated docs milestone and checked for stale counts.

## 12. Phased implementation milestones

Milestones align with the concern-grouped layout: Phase 2 delivers stage_utils.py plus research_outline.py; Phases 3-6 each deliver one concern module; Phase 7 hardens the facade and dead-code gate; Phase 8 synchronizes root documentation; Phase 9 runs final verification.

Phase 1: Shared helper consolidation. Update report_agent/usage.py (zero_usage), report_agent/rubric.py (word-boundary helper and reuse), report_agent/citations.py (verify_claims_for_settings/claim-audit mapping), report_agent/verification.py (usage helper reuse and semantic claim-audit orchestration), report_agent/evaluation.py (shared audit helper), and existing nodes.py call sites for these helpers; update related tests. Run affected tests and dead-code check.

Phase 2: Concern infrastructure and research/outline extraction. Add report_agent/stage_utils.py; create report_agent/research_outline.py containing research_node, partial-research distillation helper, and plan_outline_node; rewrite nodes.py to import/re-export these names plus current compatibility names; update tests/test_research.py, tests/test_config.py, and affected test_budget patch targets. Verify graph edges and research/outline tests.

Phase 3: Retrieval and drafting extraction. Create report_agent/retrieval_drafting.py containing retrieve_evidence_node/process helper, write_section_node, and _critic_maybe_retry; update nodes.py facade exports; update tests/test_retrieval.py, tests/test_critic.py, and affected test_budget patch targets. Verify retrieval traces, packets, critic behavior, and writing fallbacks.

Phase 4: Summary and review extraction. Create report_agent/summary_review.py containing summary node/validation/retry helpers and review node/audit summary helper; update facade exports; update tests/test_summary.py summary patch targets, tests/test_hitl.py interrupt patch targets, and affected budget summary patch targets. Verify summary gates/retries and approve/edit/reject resume flows.

Phase 5: Evaluation/revision extraction. Create report_agent/evaluation_revision.py containing deterministic evaluation, evaluator parsing, evaluate_report_node, revision validation, and revise_report_sections_node; update facade exports; update tests/test_evaluator.py get_llm patch targets, tests/test_hitl.py evaluator/revision get_llm patch targets, and affected budget evaluator/revision patch targets. Verify evaluator loop, revision protection, deterministic fallback/parsing, and revision-round behavior.

Phase 6: Compile/persistence extraction. Create report_agent/compile_persist.py containing compile_report_node, persist_report_node, output-path splitting, and settings snapshot; compile_persist imports deterministic evaluation from evaluation_revision.py one-way; update facade exports; update tests/test_evaluator.py render/write patch targets, tests/test_claims.py and tests/test_verification.py render/write patch targets, tests/test_report.py helper imports, tests/test_snapshot.py snapshot imports, and keep tests/test_hitl.py compile/resume graph-stub assertions passing. Verify compile diagnostics refresh, review flags, rendering/sanitization, and persistence behavior.

Phase 7: Facade hardening and dead-code gate. Reduce report_agent/nodes.py to imports plus explicit __all__; update scripts/check_dead_code.py to honor __all__ re-exports; add tests/test_nodes_facade.py; remove stale compatibility tuple if no longer needed. Run full suite, compileall, dead-code check, and harness smoke.

Phase 8: Documentation synchronization. Update module maps and learned notes in README.md, plan.md, and AGENTS.md (facade/concern-module names, test counts, helper usage, patch-target conventions) in a separate docs commit; do not edit these during planning. Check for stale test counts and contradictory module descriptions across README.md, plan.md, AGENTS.md, and docs/PLAN.md.

Phase 9: Final verification. Run `.venv/bin/python -m pytest tests/ -q`, `.venv/bin/python -m compileall -q report_agent app.py tests scripts`, `.venv/bin/python scripts/check_dead_code.py`, harness smoke with reports.db fixtures, and inspect compiled interactive/non-interactive graph edges using build_report_graph as in section 2. Confirm git status clean after commits.

Implementation status: Phases 1-9 completed; concern modules extracted, nodes.py reduced to a pure compatibility facade with `__all__`, helper duplication eliminated, patch targets migrated, dead-code gate updated and directly tested, documentation synchronized, and follow-up fixes landed for compile diagnostics channel persistence, HTML rendering failure diagnostics without state mutation, config upper-bound clamping and CLI override revalidation, budgeted research rescue material retention, summary digest tight-budget section retention, concrete fallback transient-exception classification, degraded persisted report status, semantic verifier shared LLM helper routing, CSP meta/header hardening, non-finite/boolean structured score validation, fail-closed non-object review resumes, review queue cap enforcement, and residual helper reuse. Current suite: 290 hermetic tests passing with compileall, dead-code gate, harness smoke, and unchanged graph topology verified.

## 13. Resolved decisions

All open decisions have been resolved to the recommended option A; no unresolved decisions remain.

1. Facade retention: option A selected — keep report_agent/nodes.py as thin compatibility facade with explicit __all__; graph.py imports remain from nodes.py facade.
2. Shared LLM invocation helper placement: option A selected — put factory/invoke helpers in stage_utils.py and pass each concern module's get_llm_with_fallback attribute.
3. Claim-audit helper placement: option A selected — add verify_claims_for_settings in citations.py and host semantic audit orchestration in verification.py.
4. Test patch migration: option A selected — migrate patch targets to owning concern modules and add facade compatibility tests.
5. Dead-code gate facade handling: option A selected — update scripts/check_dead_code.py to treat names listed in __all__ as intentional re-exports.
6. Commit granularity: option A selected — one local commit per milestone phase listed in section 12.
