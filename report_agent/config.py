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


@dataclass
class Settings:
    """Tunables for model access, research, the pipeline, and output."""

    # --- model / endpoint -------------------------------------------------
    base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", DEFAULT_BASE_URL))
    model: str = field(default_factory=lambda: _env("LLM_MODEL", DEFAULT_MODEL))
    api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", "tensorfold"))
    temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.2))
    max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 4096))
    outline_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_OUTLINE_MAX_TOKENS", 2048)
    )
    section_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_SECTION_MAX_TOKENS", 2600)
    )
    llm_timeout_s: int = field(default_factory=lambda: _env_int("LLM_TIMEOUT_S", 300))
    llm_max_retries: int = field(default_factory=lambda: _env_int("LLM_MAX_RETRIES", 2))
    # DeepSeek-V4.1 defaults to "high" reasoning effort. Thinking is OFF by
    # default here so structured output stays clean; the tensorfold endpoint
    # separates reasoning into `reasoning_content` and accepts
    # chat_template_kwargs={"enable_thinking": false} (verified by probe).
    enable_thinking: bool = field(default_factory=lambda: _env_bool("LLM_ENABLE_THINKING", False))

    # --- multi-provider fallback (optional secondary endpoint) -------------
    # If set, a connection-level failure on the primary endpoint transparently
    # retries the call against this secondary endpoint. Leave base_url empty to
    # disable fallback entirely.
    fallback_base_url: str = field(default_factory=lambda: _env("LLM_FALLBACK_BASE_URL", ""))
    fallback_model: str = field(default_factory=lambda: _env("LLM_FALLBACK_MODEL", ""))
    fallback_api_key: str = field(default_factory=lambda: _env("LLM_FALLBACK_API_KEY", ""))

    # --- research (ReAct stage) -------------------------------------------
    max_research_steps: int = field(
        default_factory=lambda: _env_int("RESEARCH_MAX_STEPS", 32)
    )
    web_search_results: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_RESULTS", 5)
    )
    web_search_timeout_s: int = field(
        default_factory=lambda: _env_int("WEB_SEARCH_TIMEOUT_S", 30)
    )
    web_fetch_max_chars: int = field(
        default_factory=lambda: _env_int("WEB_FETCH_MAX_CHARS", 4000)
    )
    web_fetch_max_bytes: int = field(
        default_factory=lambda: _env_int("WEB_FETCH_MAX_BYTES", 500_000)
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
    section_words: tuple[int, int] = (350, 600)
    # Concurrency cap for parallel section writing (Send fan-out). 0 = one
    # in-flight LLM call per section (fully parallel).
    section_max_parallel: int = field(
        default_factory=lambda: _env_int("SECTION_MAX_PARALLEL", 0)
    )

    # --- per-section critic / retry (optional quality gate) -----------------
    # When enabled, each written section is scored by a cheap LLM critic and,
    # if the score is below `critic_min_score`, rewritten once with the
    # critique attached. Off by default so it does not add latency/cost.
    critic_enabled: bool = field(default_factory=lambda: _env_bool("REPORT_ENABLE_CRITIC", False))
    # Critic prompt scores sections 0-10; retry below this threshold.
    critic_min_score: float = field(default_factory=lambda: _env_float("CRITIC_MIN_SCORE", 5.0))
    critic_max_tokens: int = field(default_factory=lambda: _env_int("CRITIC_MAX_TOKENS", 512))

    # --- output ------------------------------------------------------------
    out_dir: str = field(default_factory=lambda: _env("REPORT_OUT_DIR", "reports"))
    also_html: bool = field(default_factory=lambda: _env_bool("REPORT_HTML", True))

    # --- human-in-the-loop review (interactive mode) ---------------------
    # When True the pipeline pauses after section writing for human review
    # before synthesising the summary and compiling the final report.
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
