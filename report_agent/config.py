"""Runtime configuration for the report generation agent.

All values can be overridden via environment variables (or a local `.env`
file, see `.env.example`). Keep new knobs here — no module should hardcode
endpoint addresses or model ids.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional at import time; harmless if missing
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_BASE_URL = "http://localhost:8888/v1"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _clamp_int(value: int, lo: int, hi: int | None = None) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = lo
    n = max(lo, n)
    if hi is not None:
        n = min(hi, n)
    return n


def _clamp_float(value: float, lo: float, hi: float | None = None) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        n = lo
    n = max(lo, n)
    if hi is not None:
        n = min(hi, n)
    return n


@dataclass
class Settings:
    """Tunables for model access, research, the pipeline, and output."""

    # --- model / endpoint -------------------------------------------------
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", DEFAULT_BASE_URL))
    model: str = field(default_factory=lambda: _env("LLM_MODEL", DEFAULT_MODEL))
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "tensorfold"))
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.2))
    max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 8192))
    outline_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_OUTLINE_MAX_TOKENS", 8192)
    )
    section_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_SECTION_MAX_TOKENS", 4096)
    )
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 300))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))
    # DeepSeek-V4.1 defaults to "high" reasoning effort. Thinking is OFF by
    # default here so structured output stays clean; the tensorfold endpoint
    # separates reasoning into `reasoning_content` and accepts
    # chat_template_kwargs={"enable_thinking": false} (verified by probe).
    enable_thinking: bool = field(default_factory=lambda: _env_bool("LLM_ENABLE_THINKING", False))
    # Per-node reasoning policy: comma-separated node names that run with
    # reasoning enabled even when the global default is off. Empty string falls
    # back to `enable_thinking` for every node. The local DeepSeek-V4.1 endpoint
    # returns reasoning separately in `reasoning_content`.
    thinking_nodes: str = field(
        default_factory=lambda: _env(
            "LLM_THINKING_NODES", "research,plan_outline,evaluate_report"
        )
    )
    # Per-node reasoning effort mapping: comma-separated node=effort pairs
    # (none|low|medium|high). Explicit entries override the thinking_nodes
    # boolean policy and are passed to the local DeepSeek endpoint as
    # `reasoning_effort` so structured nodes can use bounded thinking while
    # research gets high reasoning.
    reasoning_efforts: str = field(
        default_factory=lambda: _env(
            "LLM_REASONING_EFFORTS",
            "research=high,plan_outline=medium,evaluate_report=medium,semantic_verify=low",
        )
    )
    research_max_tokens: int = field(
        default_factory=lambda: _env_int("RESEARCH_MAX_TOKENS", 16384)
    )
    summary_max_tokens: int = field(
        default_factory=lambda: _env_int("SUMMARY_MAX_TOKENS", 1200)
    )
    revise_max_tokens: int = field(
        default_factory=lambda: _env_int("REVISE_MAX_TOKENS", 4096)
    )
    # --- response caching (LLM + web retrieval) ----------------------------
    llm_cache_enabled: bool = field(
        default_factory=lambda: _env_bool("LLM_CACHE_ENABLED", True)
    )
    llm_cache_ttl_s: int = field(
        default_factory=lambda: _env_int("LLM_CACHE_TTL_S", 3600)
    )
    llm_cache_max_entries: int = field(
        default_factory=lambda: _env_int("LLM_CACHE_MAX_ENTRIES", 512)
    )
    web_cache_enabled: bool = field(
        default_factory=lambda: _env_bool("WEB_CACHE_ENABLED", True)
    )
    web_cache_ttl_s: int = field(
        default_factory=lambda: _env_int("WEB_CACHE_TTL_S", 1800)
    )
    web_cache_max_entries: int = field(
        default_factory=lambda: _env_int("WEB_CACHE_MAX_ENTRIES", 256)
    )

    # --- multi-provider fallback (optional secondary endpoint) -------------
    # If set, a connection-level failure on the primary endpoint transparently
    # retries the call against this secondary endpoint. Leave base_url empty to
    # disable fallback entirely.
    fallback_base_url: str = field(default_factory=lambda: _env("LLM_FALLBACK_BASE_URL", ""))
    fallback_model: str = field(default_factory=lambda: _env("LLM_FALLBACK_MODEL", ""))
    fallback_api_key: str = field(default_factory=lambda: _env("LLM_FALLBACK_API_KEY", ""))

    # --- claim-level evidence verification (SOTA grounding gate) -----------
    claim_audit_enabled: bool = field(
        default_factory=lambda: _env_bool("REPORT_ENABLE_CLAIM_AUDIT", True)
    )
    citation_min_coverage: float = field(
        default_factory=lambda: _env_float("CITATION_MIN_COVERAGE", 0.6)
    )
    evidence_min_overlap: float = field(
        default_factory=lambda: _env_float("EVIDENCE_MIN_OVERLAP", 0.35)
    )
    evidence_min_coverage: float = field(
        default_factory=lambda: _env_float("EVIDENCE_MIN_COVERAGE", 0.4)
    )
    require_source_evidence: bool = field(
        default_factory=lambda: _env_bool("REQUIRE_SOURCE_EVIDENCE", True)
    )

    # --- semantic claim-evidence verifier (LLM entailment pass) -------------
    semantic_verification_enabled: bool = field(
        default_factory=lambda: _env_bool("REPORT_ENABLE_SEMANTIC_VERIFICATION", True)
    )
    semantic_max_tokens: int = field(
        default_factory=lambda: _env_int("SEMANTIC_VERIFICATION_MAX_TOKENS", 12288)
    )
    semantic_max_claims: int = field(
        default_factory=lambda: _env_int("SEMANTIC_VERIFICATION_MAX_CLAIMS", 25)
    )
    semantic_evidence_char_budget: int = field(
        default_factory=lambda: _env_int(
            "SEMANTIC_VERIFICATION_EVIDENCE_CHAR_BUDGET", 12000
        )
    )

    # --- run-level budget/deadline guard -----------------------------------
    # 0 disables the corresponding guard. Remaining nodes degrade to
    # deterministic fallbacks/evaluation rather than issuing more LLM calls.
    run_token_budget: int = field(
        default_factory=lambda: _env_int("RUN_TOKEN_BUDGET", 500_000)
    )
    run_deadline_s: int = field(
        default_factory=lambda: _env_int("RUN_DEADLINE_S", 2400)
    )

    # --- research (ReAct stage) -------------------------------------------
    max_research_steps: int = field(
        default_factory=lambda: _env_int("RESEARCH_MAX_STEPS", 48)
    )
    web_search_results: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_RESULTS", 5)
    )
    web_search_timeout_s: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_TIMEOUT_S", 30)
    )
    web_fetch_max_chars: int = field(
        default_factory=lambda: _env_int("WEB_FETCH_MAX_CHARS", 12000)
    )
    web_fetch_max_bytes: int = field(
        default_factory=lambda: _env_int("WEB_FETCH_MAX_BYTES", 1_500_000)
    )
    web_fetch_timeout_s: int = field(
        default_factory=lambda: _env_int("WEB_FETCH_TIMEOUT_S", 30)
    )

    # --- pipeline ----------------------------------------------------------
    target_sections: int = field(
        default_factory=lambda: _env_int("REPORT_TARGET_SECTIONS", 5)
    )
    min_sections: int = field(default_factory=lambda: _env_int("REPORT_MIN_SECTIONS", 3))
    max_sections: int = field(default_factory=lambda: _env_int("REPORT_MAX_SECTIONS", 8))
    brief_char_budget: int = field(
        default_factory=lambda: _env_int("BRIEF_CHAR_BUDGET", 4500)
    )
    summary_digest_char_budget: int = field(
        default_factory=lambda: _env_int("SUMMARY_DIGEST_CHAR_BUDGET", 12000)
    )
    summary_word_min: int = field(
        default_factory=lambda: _env_int("SUMMARY_WORD_MIN", 150)
    )
    summary_word_max: int = field(
        default_factory=lambda: _env_int("SUMMARY_WORD_MAX", 250)
    )
    section_words: tuple[int, int] = field(
        default_factory=lambda: (
            _env_int("SECTION_WORD_MIN", 350),
            _env_int("SECTION_WORD_MAX", 600),
        )
    )
    # Concurrency cap for parallel section writing (Send fan-out). 0 = one
    # in-flight LLM call per section (fully parallel).
    section_max_parallel: int = field(
        default_factory=lambda: _env_int("SECTION_MAX_PARALLEL", 0)
    )
    # --- per-section retrieval packets (SOTA research planning) ------------
    section_retrieval_enabled: bool = field(
        default_factory=lambda: _env_bool("SECTION_RETRIEVAL_ENABLED", True)
    )
    section_retrieval_queries: int = field(
        default_factory=lambda: _env_int("SECTION_RETRIEVAL_QUERIES", 3)
    )
    section_retrieval_fetch_top: int = field(
        default_factory=lambda: _env_int("SECTION_RETRIEVAL_FETCH_TOP", 3)
    )
    section_packet_char_budget: int = field(
        default_factory=lambda: _env_int("SECTION_PACKET_CHAR_BUDGET", 9000)
    )
    section_packet_source_limit: int = field(
        default_factory=lambda: _env_int("SECTION_PACKET_SOURCE_LIMIT", 8)
    )
    section_packet_quotes_per_source: int = field(
        default_factory=lambda: _env_int("SECTION_PACKET_QUOTES_PER_SOURCE", 3)
    )
    # Parallel section retrieval workers (1 = sequential).
    section_retrieval_max_parallel: int = field(
        default_factory=lambda: _env_int("SECTION_RETRIEVAL_MAX_PARALLEL", 4)
    )

    # --- per-section critic / retry (optional quality gate) -----------------
    # When enabled, each written section is scored by a cheap LLM critic and,
    # if the score is below `critic_min_score`, rewritten once with the
    # critique attached. Off by default so it does not add latency/cost.
    critic_enabled: bool = field(default_factory=lambda: _env_bool("REPORT_ENABLE_CRITIC", False))
    # Critic prompt scores sections 0-10; retry below this threshold.
    critic_min_score: float = field(default_factory=lambda: _env_float("CRITIC_MIN_SCORE", 5.0))
    critic_max_tokens: int = field(default_factory=lambda: _env_int("CRITIC_MAX_TOKENS", 512))

    # --- report-level evaluator / bounded revision loop --------------------
    evaluator_enabled: bool = field(
        default_factory=lambda: _env_bool("REPORT_ENABLE_EVALUATOR", True)
    )
    evaluator_min_score: float = field(
        default_factory=lambda: _env_float("EVALUATOR_MIN_SCORE", 7.0)
    )
    evaluator_max_tokens: int = field(
        default_factory=lambda: _env_int("EVALUATOR_MAX_TOKENS", 12288)
    )
    evaluator_overview_char_budget: int = field(
        default_factory=lambda: _env_int("EVALUATOR_OVERVIEW_CHAR_BUDGET", 8000)
    )
    evaluator_max_revision_rounds: int = field(
        default_factory=lambda: _env_int("EVALUATOR_MAX_REVISION_ROUNDS", 2)
    )
    evaluator_max_sections_to_revise: int = field(
        default_factory=lambda: _env_int("EVALUATOR_MAX_SECTIONS_TO_REVISE", 3)
    )
    # By default human-edited sections are protected from the evaluator's
    # automatic revision loop; set true to allow automatic rewrites.
    revise_human_edits: bool = field(
        default_factory=lambda: _env_bool("REPORT_REVISE_HUMAN_EDITS", False)
    )

    # --- output ------------------------------------------------------------
    out_dir: str = field(default_factory=lambda: _env("REPORT_OUT_DIR", "reports"))
    also_html: bool = field(default_factory=lambda: _env_bool("REPORT_HTML", True))

    # --- human-in-the-loop review (interactive mode) ---------------------
    # When True the pipeline pauses after evaluation/revisions for final human
    # review before compiling and persisting the report.
    interactive_review: bool = field(default_factory=lambda: _env_bool("REPORT_INTERACTIVE_REVIEW", False))

    # --- persistence ---------------------------------------------------------
    # SQLite database for persisted reports. Empty string disables persistence.
    db_path: str = field(default_factory=lambda: _env("REPORT_DB_PATH", "reports.db"))

    # --- API server (app.py) -------------------------------------------------
    # Cap on simultaneous pipeline runs; extra requests queue up to
    # max_queued_runs before being rejected with HTTP 429.
    max_concurrent_runs: int = field(
        default_factory=lambda: _env_int("REPORT_MAX_CONCURRENT_RUNS", 2)
    )
    max_queued_runs: int = field(
        default_factory=lambda: _env_int("REPORT_MAX_QUEUED_RUNS", 8)
    )
    # Optional API auth token. When set, data endpoints require
    # `Authorization: Bearer <token>` or `X-API-Token: <token>`.
    api_token: str = field(default_factory=lambda: _env("REPORT_API_TOKEN", ""))
    # Comma-separated allowed CORS origins. Empty disables cross-origin access.
    cors_origins: str = field(default_factory=lambda: _env("REPORT_CORS_ORIGINS", ""))
    # Timeout for the /api/health model readiness probe (seconds).
    health_probe_timeout_s: int = field(
        default_factory=lambda: _env_int("HEALTH_PROBE_TIMEOUT_S", 2)
    )
    # Finished/awaiting-review tasks and their in-memory graphs are pruned after
    # this many seconds (0 disables TTL pruning). Completed/failed tasks are
    # also capped by REPORT_MAX_STORED_TASKS.
    task_ttl_seconds: int = field(
        default_factory=lambda: _env_int("REPORT_TASK_TTL_SECONDS", 3600)
    )
    max_stored_tasks: int = field(
        default_factory=lambda: _env_int("REPORT_MAX_STORED_TASKS", 200)
    )

    def __post_init__(self) -> None:
        """Validate/clamp configuration invariants so no invalid knob crashes a run."""
        self.normalize()

    def normalize(self) -> None:
        """Validate/clamp configuration invariants (idempotent after post-init mutations)."""
        self.base_url = (self.base_url or DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
        self.model = (self.model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.api_key = (self.api_key or "tensorfold").strip() or "tensorfold"
        self.temperature = _clamp_float(self.temperature, 0.0, 2.0)
        self.max_tokens = _clamp_int(self.max_tokens, 1)
        self.outline_max_tokens = _clamp_int(self.outline_max_tokens, 1)
        self.section_max_tokens = _clamp_int(self.section_max_tokens, 1)
        self.llm_timeout_s = _clamp_int(self.llm_timeout_s, 1)
        self.llm_max_retries = _clamp_int(self.llm_max_retries, 0)
        raw_thinking_nodes = self.thinking_nodes or ""
        thinking_list = [
            token.strip().lower()
            for token in raw_thinking_nodes.split(",")
            if token.strip()
        ]
        self.thinking_nodes = ",".join(dict.fromkeys(thinking_list))
        valid_efforts = {"none", "low", "medium", "high"}
        effort_map: dict[str, str] = {}
        for token in (self.reasoning_efforts or "").split(","):
            if "=" not in token:
                continue
            name, effort = token.split("=", 1)
            name = name.strip().lower()
            effort = effort.strip().lower()
            if name and effort in valid_efforts:
                effort_map[name] = effort
        self.reasoning_efforts = ",".join(
            f"{name}={effort}" for name, effort in effort_map.items()
        )
        self.run_token_budget = _clamp_int(self.run_token_budget, 0)
        self.run_deadline_s = _clamp_int(self.run_deadline_s, 0)
        self.research_max_tokens = _clamp_int(self.research_max_tokens, 1)
        self.summary_max_tokens = _clamp_int(self.summary_max_tokens, 1)
        self.revise_max_tokens = _clamp_int(self.revise_max_tokens, 1)
        self.llm_cache_ttl_s = _clamp_int(self.llm_cache_ttl_s, 1)
        self.llm_cache_max_entries = _clamp_int(self.llm_cache_max_entries, 1)
        self.web_cache_ttl_s = _clamp_int(self.web_cache_ttl_s, 1)
        self.web_cache_max_entries = _clamp_int(self.web_cache_max_entries, 1)
        self.fallback_base_url = (self.fallback_base_url or "").strip()
        self.fallback_model = (self.fallback_model or "").strip()
        self.fallback_api_key = (self.fallback_api_key or "").strip()

        self.citation_min_coverage = _clamp_float(self.citation_min_coverage, 0.0, 1.0)
        self.evidence_min_overlap = _clamp_float(self.evidence_min_overlap, 0.0, 1.0)
        self.evidence_min_coverage = _clamp_float(self.evidence_min_coverage, 0.0, 1.0)
        self.semantic_max_tokens = _clamp_int(self.semantic_max_tokens, 1)
        self.semantic_max_claims = _clamp_int(self.semantic_max_claims, 1, 100)
        self.semantic_evidence_char_budget = _clamp_int(
            self.semantic_evidence_char_budget, 400
        )

        self.max_research_steps = _clamp_int(self.max_research_steps, 1, 256)
        self.web_search_results = _clamp_int(self.web_search_results, 1)
        self.web_search_timeout_s = _clamp_int(self.web_search_timeout_s, 1)
        self.web_fetch_max_chars = _clamp_int(self.web_fetch_max_chars, 1)
        self.web_fetch_max_bytes = _clamp_int(self.web_fetch_max_bytes, 1)
        self.web_fetch_timeout_s = _clamp_int(self.web_fetch_timeout_s, 1)

        min_sections = _clamp_int(self.min_sections, 1, 12)
        max_sections = _clamp_int(self.max_sections, min_sections, 12)
        self.min_sections = min_sections
        self.max_sections = max_sections
        self.target_sections = _clamp_int(self.target_sections, min_sections, max_sections)
        self.brief_char_budget = _clamp_int(self.brief_char_budget, 100)
        self.summary_digest_char_budget = _clamp_int(
            self.summary_digest_char_budget, 400
        )
        summary_word_min = _clamp_int(self.summary_word_min, 1)
        summary_word_max = _clamp_int(self.summary_word_max, summary_word_min)
        self.summary_word_min = summary_word_min
        self.summary_word_max = summary_word_max

        words = self.section_words
        if isinstance(words, (list, tuple)) and len(words) == 2:
            word_min = _clamp_int(words[0], 1)
            word_max = _clamp_int(words[1], word_min)
            self.section_words = (word_min, word_max)
        else:
            self.section_words = (350, 600)
        self.section_max_parallel = _clamp_int(self.section_max_parallel, 0, max_sections)
        self.section_retrieval_queries = _clamp_int(self.section_retrieval_queries, 1)
        self.section_retrieval_fetch_top = _clamp_int(self.section_retrieval_fetch_top, 0)
        self.section_packet_char_budget = _clamp_int(self.section_packet_char_budget, 300)
        self.section_packet_source_limit = _clamp_int(self.section_packet_source_limit, 1)
        self.section_packet_quotes_per_source = _clamp_int(
            self.section_packet_quotes_per_source, 1
        )
        self.section_retrieval_max_parallel = _clamp_int(
            self.section_retrieval_max_parallel, 1, max_sections
        )

        self.critic_min_score = _clamp_float(self.critic_min_score, 0.0, 10.0)
        self.critic_max_tokens = _clamp_int(self.critic_max_tokens, 1)
        self.evaluator_min_score = _clamp_float(self.evaluator_min_score, 0.0, 10.0)
        self.evaluator_max_tokens = _clamp_int(self.evaluator_max_tokens, 1)
        self.evaluator_overview_char_budget = _clamp_int(
            self.evaluator_overview_char_budget, 400
        )
        self.evaluator_max_revision_rounds = _clamp_int(
            self.evaluator_max_revision_rounds, 0, 8
        )
        self.evaluator_max_sections_to_revise = _clamp_int(
            self.evaluator_max_sections_to_revise, 1, max_sections
        )

        self.out_dir = (self.out_dir or "reports").strip() or "reports"
        self.db_path = (self.db_path or "").strip()
        self.max_concurrent_runs = _clamp_int(self.max_concurrent_runs, 1, 64)
        self.max_queued_runs = _clamp_int(self.max_queued_runs, 0, 256)
        self.api_token = (self.api_token or "").strip()
        self.cors_origins = (self.cors_origins or "").strip()
        self.health_probe_timeout_s = _clamp_int(self.health_probe_timeout_s, 1)
        self.task_ttl_seconds = _clamp_int(self.task_ttl_seconds, 0)
        self.max_stored_tasks = _clamp_int(self.max_stored_tasks, 0, 1000)
