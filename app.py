"""FastAPI server exposing the report-generation pipeline.

Run:
    .venv/bin/python app.py            # or: uvicorn app:app --port 8000
    API_HOST / API_PORT env vars control bind address (defaults: 127.0.0.1:8000)

Endpoints:
    GET    /                          web UI (index.html)
    GET    /api/health                service + pipeline status
    POST   /api/reports               start a report (202 + task_id)
    GET    /api/tasks/{task_id}       task lifecycle / progress
    GET    /api/reports               persisted report library
    GET    /api/reports/{id}          full report (markdown, html, sections…)
    GET    /api/reports/{id}/download download .md or .html (?format=md|html)
    DELETE /api/reports/{id}          remove a report (row + files)

Each run gets its own Settings, LangGraph graph, per-run SourceRegistry and
SQLite connection, so concurrent runs never share mutable state. Concurrency
is capped by `REPORT_MAX_CONCURRENT_RUNS` (run semaphore); extra requests
queue up to `REPORT_MAX_QUEUED_RUNS` before being rejected with HTTP 429.
"""

from __future__ import annotations

import hmac
import os
import threading
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator

from report_agent import Settings, __version__, build_report_graph
from report_agent.persistence import ReportStore
from report_agent.phases import PHASE_STEP as PHASES
from report_agent.report import REPORT_HTML_CSP
from report_agent.usage import add_usage, zero_usage

_INDEX_HTML = Path(__file__).resolve().parent / "index.html"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _resolve_out_dir(base_dir: str, requested: str | None) -> str:
    """Resolve a requested out_dir safely under the configured output root.

    Relative paths are interpreted under ``base_dir``; traversal and absolute
    paths outside the configured root are rejected.
    """
    root = Path(base_dir).resolve()
    if requested is None or not str(requested).strip():
        return str(root)
    raw = Path(str(requested).strip())
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"out_dir must stay within configured output root {root}") from exc
    return str(candidate)


def _contained_file_path(root_dir: str, raw_path: str) -> Path | None:
    """Return the resolved file path only when inside the configured output root."""
    if not raw_path:
        return None
    root = Path(root_dir).resolve()
    p = Path(raw_path)
    if not p.is_absolute():
        p = Path.cwd() / p
    try:
        resolved = p.resolve()
        resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    return resolved


def _require_auth(settings: Settings, request: Request) -> None:
    """Optional bearer-token auth for API data endpoints."""
    expected = (settings.api_token or "").strip()
    if not expected:
        return
    candidate = request.headers.get("x-api-token", "").strip()
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        candidate = auth[7:].strip()
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: provide Authorization: Bearer <token> or X-API-Token",
        )


def _probe_model_status(settings: Settings) -> dict:
    """Probe the configured OpenAI-compatible /models endpoint for readiness."""
    base = (settings.base_url or "").rstrip("/")
    timeout = max(1, int(settings.health_probe_timeout_s or 2))
    headers = {}
    if settings.api_key:
        headers["Authorization"] = f"Bearer {settings.api_key}"
    try:
        resp = requests.get(f"{base}/models", headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        models = [
            str(m.get("id"))
            for m in payload.get("data", [])
            if isinstance(m, dict) and m.get("id")
        ]
        model_served = settings.model in models
        reachable = True
        status = "ok" if model_served else "degraded"
        detail = "" if model_served else f"model {settings.model!r} not listed in /models"
    except Exception as exc:  # noqa: BLE001 - health must never raise
        reachable = False
        model_served = False
        status = "degraded"
        detail = f"{type(exc).__name__}: {str(exc)[:160]}"
    return {
        "status": status,
        "reachable": reachable,
        "model_served": model_served,
        "detail": detail,
        "base_url": settings.base_url,
        "fallback_configured": bool(settings.fallback_base_url),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class ReportRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500, description="Topic to research and report on")
    sections: int | None = Field(None, description="Target section count (validated against configured bounds)")
    out_dir: str | None = Field(None, max_length=256, description="Override output directory for this run")
    interactive: bool = Field(False, description="Pause after evaluation and revisions for final human review before compile")

    @field_validator("topic")
    @classmethod
    def _strip_and_validate_topic(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("topic must be at least 3 characters after trimming whitespace")
        if len(value) > 500:
            raise ValueError("topic must be at most 500 characters after trimming whitespace")
        return value


class TaskState(BaseModel):
    task_id: str
    topic: str
    status: str  # queued | running | awaiting_review | completed | failed
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    phase: str | None = None
    sections_done: int = 0
    sections_total: int = 0
    log: list[str] = Field(default_factory=list)
    report_id: int | None = None
    error: str | None = None
    review_payload: dict | None = None
    token_usage: dict = Field(default_factory=zero_usage)


class SectionEdit(BaseModel):
    index: int = Field(..., ge=0, description="Zero-based outline section index")
    body: str = Field(..., min_length=1, description="Replacement section body")

    @field_validator("body")
    @classmethod
    def _strip_and_validate_body(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("section body must not be empty after trimming whitespace")
        return stripped


class ReviewDecision(BaseModel):
    action: Literal["approve", "edit", "reject"] = Field(
        "approve",
        description=(
            "'approve' to compile the evaluated report (section edits may be included), "
            "'edit' to apply edits and refresh summary/evaluation, 'reject' to cancel"
        ),
    )
    feedback: str = Field("", description="Optional reviewer notes")
    sections: list[SectionEdit] | None = Field(
        None, description="Optional section edits: [{index, body}]"
    )


class ReportSummary(BaseModel):
    id: int
    topic: str
    title: str
    section_count: int
    source_count: int
    word_count: int
    status: str
    created_at: str
    md_path: str = ""
    html_path: str = ""
    model: str = ""
    revision_rounds: int = 0
    token_usage: dict = Field(default_factory=dict)


class ReportDetail(ReportSummary):
    markdown: str = ""
    html: str = ""
    outline: dict = Field(default_factory=dict)
    sections: list = Field(default_factory=list)
    sources: list = Field(default_factory=list)
    errors: list = Field(default_factory=list)
    claim_audit: dict = Field(default_factory=dict)
    report_evaluation: dict = Field(default_factory=dict)
    retrieval_trace: dict = Field(default_factory=dict)
    settings_snapshot: dict = Field(default_factory=dict)
    review_metadata: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Task registry
# ---------------------------------------------------------------------------


def _new_task(task_id: str, topic: str) -> dict:
    return {
        "task_id": task_id,
        "topic": topic,
        "status": "queued",
        "created_at": _now(),
        "started_at": None,
        "finished_at": None,
        "phase": None,
        "sections_done": 0,
        "sections_total": 0,
        "log": deque(maxlen=200),
        "report_id": None,
        "error": None,
        "review_payload": None,
        "token_usage": zero_usage(),
    }


def _log(task: dict, line: str) -> None:
    task["log"].append(f"[{datetime.now().strftime('%H:%M:%S')}] {line}")


def _queued_task_count(tasks: dict[str, dict]) -> int:
    return sum(1 for t in tasks.values() if t.get("status") == "queued")


def _task_response(task: dict) -> dict:
    return TaskState(**{**task, "log": list(task["log"])}).model_dump()


def _accumulate_usage(task: dict, update: dict) -> None:
    """Fold a node's token-usage dict into the task's running total."""
    usage = update.get("usage")
    if isinstance(usage, dict):
        add_usage(task["token_usage"], usage)


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _prune_tasks_locked(state) -> None:
    """Drop stale finished/awaiting-review tasks and their graphs.

    Caller must hold ``state.tasks_lock``.
    """
    settings = state.settings
    ttl = settings.task_ttl_seconds
    max_tasks = settings.max_stored_tasks
    now = datetime.now()
    if ttl > 0:
        stale = []
        for tid, task in list(state.tasks.items()):
            if task.get("status") in ("completed", "failed", "awaiting_review"):
                ts = _parse_timestamp(
                    task.get("finished_at") or task.get("started_at") or task.get("created_at")
                )
                if ts is not None and (now - ts).total_seconds() > ttl:
                    stale.append(tid)
        for tid in stale:
            state.tasks.pop(tid, None)
            state.graphs.pop(tid, None)
    if max_tasks > 0 and len(state.tasks) > max_tasks:
        removable = [
            (tid, task)
            for tid, task in state.tasks.items()
            if task.get("status") in ("completed", "failed", "awaiting_review")
        ]
        removable.sort(
            key=lambda item: (
                item[1].get("finished_at")
                or item[1].get("started_at")
                or item[1].get("created_at")
                or ""
            )
        )
        for tid, _ in removable:
            if len(state.tasks) <= max_tasks:
                break
            state.tasks.pop(tid, None)
            state.graphs.pop(tid, None)


def _apply_update(task: dict, node: str, update: dict) -> None:
    """Apply one streamed node update to a task record (caller holds lock)."""
    _accumulate_usage(task, update)
    task["phase"] = PHASES.get(node, node)
    if node == "research":
        _log(
            task,
            f"research complete: {len(update.get('research_brief') or '')} chars, "
            f"{len(update.get('sources') or [])} sources",
        )
    elif node == "plan_outline":
        outline = update.get("outline") or {}
        task["sections_total"] = len(outline.get("sections") or [])
        _log(
            task,
            f"outline: {outline.get('report_title', '')} "
            f"({task['sections_total']} sections)",
        )
    elif node == "write_section":
        secs = update.get("sections") or []
        task["sections_done"] += len(secs)
        if secs:
            heading = secs[0].get("heading", "")
            _log(task, f"section done: {heading}")
    elif node == "persist_report":
        task["report_id"] = update.get("report_id")
        if task["report_id"] is not None:
            _log(task, f"persisted report id={task['report_id']}")
        else:
            _log(task, "persistence: see notes above")
    else:
        _log(task, f"{node} complete")


def _fail_task_locked(
    state, task_id: str, task: dict, error: str, log_prefix: str = "FAILED"
) -> None:
    """Mark a task failed and drop its graph; caller holds tasks_lock."""
    task["status"] = "failed"
    task["error"] = error
    task["finished_at"] = _now()
    _log(task, f"{log_prefix}: {error}")
    state.graphs.pop(task_id, None)


def _stream_task_updates(state, task: dict, stream_iter) -> bool:
    """Stream graph updates into the task record; True when paused for review."""
    paused = False
    for chunk in stream_iter:
        if "__interrupt__" in chunk:
            interrupt_val = chunk["__interrupt__"][0].value
            with state.tasks_lock:
                task["status"] = "awaiting_review"
                task["phase"] = "review"
                task["review_payload"] = interrupt_val
                _log(task, "paused: awaiting final human review of evaluated report")
            paused = True
            break
        for node, update in chunk.items():
            with state.tasks_lock:
                _apply_update(task, node, update)
    return paused


def _worker(
    app: FastAPI,
    task_id: str,
    topic: str,
    sections: int | None,
    out_dir: str | None,
    interactive: bool = False,
) -> None:
    """Run one full pipeline in a background thread and track progress."""
    state = app.state
    semaphore: threading.Semaphore = state.runs_semaphore

    semaphore.acquire()
    try:
        with state.tasks_lock:
            task = state.tasks.get(task_id)
            if task is None:
                return
            state.active_runs += 1
            task["status"] = "running"
            task["started_at"] = _now()
            _log(task, "pipeline started")

        try:
            run_settings = replace(state.settings)
            run_settings.db_path = state.settings.db_path
            run_settings.out_dir = _resolve_out_dir(state.settings.out_dir, out_dir)
            if sections is not None:
                run_settings.target_sections = max(
                    run_settings.min_sections,
                    min(run_settings.max_sections, sections),
                )
            run_settings.normalize()
            interactive = bool(interactive or run_settings.interactive_review)

            graph = build_report_graph(run_settings, interactive=interactive)
            cfg = {"configurable": {"thread_id": f"api-{task_id}"}}
            with state.tasks_lock:
                state.graphs[task_id] = (graph, cfg)

            paused = _stream_task_updates(
                state,
                task,
                graph.stream({"topic": topic}, cfg, stream_mode="updates"),
            )
            if paused:
                return  # graph kept in state.graphs; active_runs decremented in finally
            with state.tasks_lock:
                task["status"] = "completed"
                task["finished_at"] = _now()
                _log(task, "pipeline finished")
                state.graphs.pop(task_id, None)
        except Exception as exc:  # noqa: BLE001 - task must record, never raise
            with state.tasks_lock:
                _fail_task_locked(state, task_id, task, f"{type(exc).__name__}: {exc}")
        finally:
            with state.tasks_lock:
                state.active_runs = max(0, state.active_runs - 1)
    finally:
        semaphore.release()


def _resume_worker(app: FastAPI, task_id: str, decision: dict) -> None:
    """Resume an interrupted final-review graph in a concurrency-limited background thread."""
    state = app.state
    semaphore: threading.Semaphore = state.runs_semaphore

    semaphore.acquire()
    try:
        with state.tasks_lock:
            task = state.tasks.get(task_id)
            entry = state.graphs.get(task_id)
            if task is None or entry is None:
                if task is not None:
                    _fail_task_locked(
                        state,
                        task_id,
                        task,
                        "Graph state not available",
                        "FAILED during resume",
                    )
                return
            state.active_runs += 1
            task["status"] = "running"
            task["phase"] = "review"
            task["review_payload"] = None
            _log(task, "review resume started")

        graph, cfg = entry
        try:
            paused = _stream_task_updates(
                state,
                task,
                graph.stream(Command(resume=decision), cfg, stream_mode="updates"),
            )
            if paused:
                return
            try:
                final_state = graph.get_state(cfg).values or {}
            except Exception:  # noqa: BLE001
                final_state = {}
            with state.tasks_lock:
                if final_state.get("review_rejected"):
                    task["status"] = "failed"
                    task["error"] = "Rejected by reviewer"
                    task["finished_at"] = _now()
                    if final_state.get("usage"):
                        task["token_usage"] = final_state["usage"]
                    _log(task, "rejected by reviewer")
                    state.graphs.pop(task_id, None)
                else:
                    task["report_id"] = final_state.get("report_id")
                    if final_state.get("usage"):
                        task["token_usage"] = final_state["usage"]
                    task["status"] = "completed"
                    task["finished_at"] = _now()
                    _log(task, f"review {decision.get('action', 'approve')}, pipeline resumed")
                    state.graphs.pop(task_id, None)
        except Exception as exc:  # noqa: BLE001
            with state.tasks_lock:
                _fail_task_locked(
                    state,
                    task_id,
                    task,
                    f"{type(exc).__name__}: {exc}",
                    "FAILED during resume",
                )
        finally:
            with state.tasks_lock:
                state.active_runs = max(0, state.active_runs - 1)
    finally:
        semaphore.release()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    settings.normalize()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.settings.db_path and app.state.store is None:
            app.state.store = ReportStore(app.state.settings.db_path)
        yield
        store = app.state.store
        if store is not None:
            store.close()
            app.state.store = None

    app = FastAPI(
        title="Report Generation Agent API",
        version=__version__,
        description="Research + parallel section writing -> professional reports, "
        "served by a local LLM.",
        lifespan=lifespan,
    )
    origins = [o.strip() for o in (settings.cors_origins or "").split(",") if o.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "X-API-Token"],
        )
    app.state.settings = settings
    app.state.store = None
    app.state.tasks = {}
    app.state.tasks_lock = threading.Lock()
    app.state.runs_semaphore = threading.Semaphore(max(1, settings.max_concurrent_runs))
    app.state.active_runs = 0
    app.state.graphs: dict[str, tuple] = {}

    # -- UI ------------------------------------------------------------------

    @app.get("/")
    def index() -> object:
        if _INDEX_HTML.is_file():
            return FileResponse(_INDEX_HTML)
        return PlainTextResponse(
            "<html><body>Web UI not found: put <code>index.html</code> next to "
            "app.py. API docs: <a href='/docs'>/docs</a></body></html>",
            media_type="text/html",
        )

    # -- health ----------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict:
        s: Settings = app.state.settings
        probe = _probe_model_status(s)
        with app.state.tasks_lock:
            _prune_tasks_locked(app.state)
            queued = sum(1 for t in app.state.tasks.values() if t["status"] == "queued")
            running = sum(1 for t in app.state.tasks.values() if t["status"] == "running")
            active_runs = app.state.active_runs
        return {
            "status": probe["status"],
            "version": __version__,
            "model": s.model,
            "base_url": s.base_url,
            "llm_reachable": probe["reachable"],
            "model_served": probe["model_served"],
            "llm_detail": probe["detail"],
            "fallback_configured": probe["fallback_configured"],
            "db_path": s.db_path,
            "out_dir": s.out_dir,
            "min_sections": s.min_sections,
            "max_sections": s.max_sections,
            "target_sections": s.target_sections,
            "max_concurrent_runs": s.max_concurrent_runs,
            "active_runs": active_runs,
            "queued": queued,
            "running": running,
        }

    # -- tasks ---------------------------------------------------------------

    @app.post("/api/reports", status_code=202)
    def start_report(req: ReportRequest, request: Request) -> dict:
        _require_auth(app.state.settings, request)
        if req.sections is not None:
            lo = app.state.settings.min_sections
            hi = app.state.settings.max_sections
            if not lo <= req.sections <= hi:
                raise HTTPException(
                    status_code=422,
                    detail=f"sections must be between {lo} and {hi}",
                )
        if req.out_dir is not None:
            try:
                _resolve_out_dir(app.state.settings.out_dir, req.out_dir)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        with app.state.tasks_lock:
            _prune_tasks_locked(app.state)
            queued_count = _queued_task_count(app.state.tasks)
            if queued_count >= app.state.settings.max_queued_runs:
                raise HTTPException(
                    status_code=429,
                    detail="Too many queued reports; try again shortly",
                    headers={"Retry-After": "10"},
                )
            task_id = uuid.uuid4().hex[:12]
            app.state.tasks[task_id] = _new_task(task_id, req.topic)
            response = {"task_id": task_id, "status": "queued", "topic": req.topic}
        threading.Thread(
            target=_worker,
            args=(app, task_id, req.topic, req.sections, req.out_dir, req.interactive),
            daemon=True,
        ).start()
        return response

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str, request: Request) -> dict:
        _require_auth(app.state.settings, request)
        with app.state.tasks_lock:
            _prune_tasks_locked(app.state)
            task = app.state.tasks.get(task_id)
            response = _task_response(task) if task is not None else None
        if response is None:
            raise HTTPException(status_code=404, detail="Unknown task_id")
        return response

    # -- persisted reports -----------------------------------------------------

    def _store() -> ReportStore:
        if app.state.store is None:
            raise HTTPException(status_code=503, detail="Persistence is disabled")
        return app.state.store

    @app.get("/api/reports")
    def list_reports(request: Request, limit: int = 50, offset: int = 0) -> dict:
        _require_auth(app.state.settings, request)
        limit = max(1, min(200, limit))
        offset = max(0, offset)
        rows = _store().list_reports(limit=limit, offset=offset)
        return {
            "reports": [ReportSummary(**r).model_dump() for r in rows],
            "limit": limit,
            "offset": offset,
        }

    @app.get("/api/reports/{report_id}", response_model=ReportDetail)
    def get_report(report_id: int, request: Request) -> dict:
        _require_auth(app.state.settings, request)
        row = _store().get_report(report_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Report not found")
        return {
            "id": row["id"],
            "topic": row["topic"],
            "title": row["title"],
            "section_count": row["section_count"],
            "source_count": row["source_count"],
            "word_count": row["word_count"],
            "status": row["status"],
            "created_at": row["created_at"],
            "md_path": row.get("md_path", ""),
            "html_path": row.get("html_path", ""),
            "model": row.get("model", ""),
            "revision_rounds": int(row.get("revision_rounds") or 0),
            "markdown": row.get("markdown", ""),
            "html": row.get("html", ""),
            "outline": row.get("outline") or {},
            "sections": row.get("sections") or [],
            "sources": row.get("sources") or [],
            "errors": row.get("errors") or [],
            "token_usage": row.get("token_usage") or {},
            "claim_audit": row.get("claim_audit") or {},
            "report_evaluation": row.get("report_evaluation") or {},
            "retrieval_trace": row.get("retrieval_trace") or {},
            "settings_snapshot": row.get("settings_snapshot") or {},
            "review_metadata": row.get("review_metadata") or {},
        }

    @app.post("/api/tasks/{task_id}/review")
    def review_task(task_id: str, body: ReviewDecision, request: Request) -> dict:
        """Queue resume of an awaiting final-review report task in the worker pool."""
        _require_auth(app.state.settings, request)
        decision: dict = {"action": body.action, "feedback": body.feedback}
        if body.sections:
            decision["sections"] = [s.model_dump() for s in body.sections]
        with app.state.tasks_lock:
            _prune_tasks_locked(app.state)
            task = app.state.tasks.get(task_id)
            entry = app.state.graphs.get(task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="Unknown task_id")
            if task["status"] != "awaiting_review":
                raise HTTPException(
                    status_code=409,
                    detail=f"Task is not awaiting review (status={task['status']})",
                )
            if entry is None:
                raise HTTPException(status_code=409, detail="Graph state not available")
            queued_count = _queued_task_count(app.state.tasks)
            if queued_count >= app.state.settings.max_queued_runs:
                raise HTTPException(
                    status_code=429,
                    detail="Too many queued reviews; try again shortly",
                    headers={"Retry-After": "10"},
                )
            # Atomically claim the task so duplicate review POSTs get 409.
            task["status"] = "queued"
            task["phase"] = "review"
            task["review_payload"] = None
            _log(task, f"review {body.action}: resume queued")
            response = _task_response(task)
        threading.Thread(
            target=_resume_worker,
            args=(app, task_id, decision),
            daemon=True,
        ).start()
        return response

    @app.get("/api/reports/{report_id}/download")
    def download_report(report_id: int, request: Request, format: Literal["md", "html"] = "md") -> object:
        _require_auth(app.state.settings, request)
        row = _store().get_report(report_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Report not found")
        if format == "md":
            path, body, media = row.get("md_path", ""), row.get("markdown", ""), "text/markdown"
            filename = row.get("filename_md") or f"report-{report_id}.md"
        else:
            path, body, media = row.get("html_path", ""), row.get("html", ""), "text/html"
            filename = row.get("filename_html") or f"report-{report_id}.html"
        p = _contained_file_path(app.state.settings.out_dir, path)
        headers = (
            {"Content-Security-Policy": REPORT_HTML_CSP}
            if format == "html"
            else {}
        )
        if p is not None and p.is_file():
            return FileResponse(
                p,
                media_type=media,
                filename=filename,
                headers=headers or None,
            )
        if body:
            return PlainTextResponse(
                body,
                media_type=media,
                headers={
                    **headers,
                    "Content-Disposition": f'attachment; filename="{filename}"',
                },
            )
        raise HTTPException(status_code=404, detail=f"No {format} content stored for this report")

    @app.delete("/api/reports/{report_id}")
    def delete_report(report_id: int, request: Request) -> dict:
        _require_auth(app.state.settings, request)
        row = _store().get_report(report_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Report not found")
        deleted = _store().delete_report(report_id)
        for key in ("md_path", "html_path"):
            p = _contained_file_path(app.state.settings.out_dir, row.get(key) or "")
            if p is not None and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        return {"deleted": bool(deleted), "id": report_id}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.environ.get("API_HOST", "127.0.0.1"),
        port=int(os.environ.get("API_PORT", "8000")),
    )
