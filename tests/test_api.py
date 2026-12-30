"""Tests for app.py — the FastAPI server (hermetic: fake worker, tmp DB)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import create_app
from report_agent import Settings
from report_agent.persistence import ReportStore
from report_agent.phases import PHASES_BASE, PHASES_INTERACTIVE
from report_agent.report import REPORT_HTML_CSP

# ---------------------------------------------------------------------------
# Fake pipeline worker: completes a task by inserting a DB row directly,
# so no LLM / network / real pipeline is involved.
# ---------------------------------------------------------------------------


def _fake_worker_factory(fail: bool = False):
    def fake_worker(app, task_id: str, topic: str, sections, out_dir, interactive: bool = False):
        task = app.state.tasks[task_id]
        task["status"] = "running"
        task["started_at"] = "now"
        task["phase"] = "persist"
        task["sections_total"] = 5
        task["sections_done"] = 5
        task["log"].append("[fake] pipeline started")
        if fail:
            task["status"] = "failed"
            task["error"] = "FakeError: simulated pipeline crash"
            task["finished_at"] = "now"
            task["log"].append("[fake] FAILED")
            return
        store = ReportStore(app.state.settings.db_path)
        md_file = Path(app.state.settings.out_dir) / "fake-report.md"
        md_file.parent.mkdir(parents=True, exist_ok=True)
        md_file.write_text("# Fake Report\n\nBody.\n", encoding="utf-8")
        rid = store.save_report(
            {
                "topic": topic,
                "title": f"Fake Report for {topic}",
                "markdown": "# Fake Report\n\nBody.\n",
                "html": "<html><body>fake</body></html>",
                "outline": {"report_title": "Fake", "sections": []},
                "sections": [{"heading": "S1", "body": "b", "index": 0}],
                "sources": [{"id": 1, "title": "Src", "url": "https://x", "snippet": "s"}],
                "errors": [],
                "section_count": 5,
                "source_count": 1,
                "word_count": 4,
                "status": "completed",
                "md_path": str(md_file),
                "html_path": "",
                "filename_md": "fake-report.md",
                "filename_html": "",
                "created_at": "2026-01-01T00:00:00",
            }
        )
        store.close()
        task["report_id"] = rid
        task["status"] = "completed"
        task["finished_at"] = "now"
        task["log"].append("[fake] completed")

    return fake_worker


@pytest.fixture()
def app_env(tmp_path: Path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "api.db"),
        out_dir=str(tmp_path / "out"),
        max_concurrent_runs=2,
        max_queued_runs=8,
    )
    monkeypatch.setattr(app_module, "_worker", _fake_worker_factory())
    monkeypatch.setattr(app_module, "_probe_model_status", _stub_probe)
    return settings


def _stub_probe(settings: Settings) -> dict:
    return {
        "status": "ok",
        "reachable": True,
        "model_served": True,
        "detail": "",
        "base_url": settings.base_url,
        "fallback_configured": bool(settings.fallback_base_url),
    }


@pytest.fixture()
def client(app_env) -> TestClient:
    app = create_app(app_env)
    with TestClient(app) as c:
        yield c
    # force-finish any worker threads before teardown (fakes return instantly)
    time.sleep(0.05)


def _wait_task(client: TestClient, task_id: str, want: str, timeout: float = 5.0, headers: dict | None = None) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = client.get(f"/api/tasks/{task_id}", headers=headers).json()
        if last["status"] == want:
            return last
        time.sleep(0.02)
    assert last is not None, f"task {task_id} vanished while waiting for {want!r}"
    raise AssertionError(f"task {task_id} did not reach {want!r}: {last}")


# ---------------------------------------------------------------------------
# Health / UI
# ---------------------------------------------------------------------------


def test_health(client, app_env):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert body["db_path"] == app_env.db_path
    assert body["target_sections"] == app_env.target_sections
    assert body["active_runs"] == 0


def test_index_html_served(client, tmp_path):
    # The real index.html lives next to app.py (written by the UI package).
    root_index = Path(app_module.__file__).parent / "index.html"
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    if root_index.is_file():
        assert "Report" in r.text or "report" in r.text.lower()
    else:  # graceful fallback page when the UI is absent
        assert "Web UI not found" in r.text


def test_index_html_final_review_ui_sync(client):
    text = client.get("/").text
    assert "Pause for final human review after evaluation" in text
    assert 'id="reviewSummary"' in text
    assert 'id="reviewEval"' in text
    assert 'id="reviewAudit"' in text
    assert "audit.issue_count" in text
    assert "Approve &amp; Compile" in text
    assert (
        f'PHASES_BASE={json.dumps(list(PHASES_BASE), separators=(",", ":"))}'
        in text
    )
    assert (
        f'PHASES_INTER={json.dumps(list(PHASES_INTERACTIVE), separators=(",", ":"))}'
        in text
    )
    assert 'if(phase==="revise")phase="evaluate"' in text


def test_create_app_defers_db_initialization_to_lifespan(tmp_path, monkeypatch):
    db_path = tmp_path / "lazy.db"
    settings = Settings(db_path=str(db_path), out_dir=str(tmp_path / "lazy-out"))
    app = create_app(settings)
    assert app.state.store is None
    assert not db_path.exists()

    monkeypatch.setattr(app_module, "_probe_model_status", _stub_probe)
    with TestClient(app) as c:
        assert app.state.store is not None
        assert db_path.exists()
        assert c.get("/api/health").status_code == 200
    assert app.state.store is None
    with TestClient(app) as c:
        assert app.state.store is not None
        assert c.get("/api/health").status_code == 200


def test_index_html_supports_optional_api_token(client):
    text = client.get("/").text
    assert "apiToken" in text
    assert "Authorization" in text
    assert "function download(" in text
    assert "download(${r.id},'md')" in text


# ---------------------------------------------------------------------------
# Task lifecycle
# ---------------------------------------------------------------------------


def test_post_validation(client):
    assert client.post("/api/reports", json={}).status_code == 422  # missing topic
    assert client.post("/api/reports", json={"topic": "ab"}).status_code == 422  # too short
    assert client.post("/api/reports", json={"topic": "   "}).status_code == 422  # whitespace only
    assert client.post("/api/reports", json={"topic": "x" * 501}).status_code == 422
    assert client.post("/api/reports", json={"topic": "topic", "sections": 2}).status_code == 422
    assert client.post("/api/reports", json={"topic": "topic", "sections": 9}).status_code == 422


def test_section_bounds_follow_server_settings(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "bounds.db"),
        out_dir=str(tmp_path / "bounds-out"),
        min_sections=1,
        max_sections=12,
    )

    def noop_worker(app, task_id, topic, sections, out_dir, interactive=False):
        return

    monkeypatch.setattr(app_module, "_worker", noop_worker)
    monkeypatch.setattr(app_module, "_probe_model_status", _stub_probe)
    with TestClient(create_app(settings)) as c:
        assert c.post("/api/reports", json={"topic": "bounds", "sections": 9}).status_code == 202
        assert c.post("/api/reports", json={"topic": "bounds", "sections": 1}).status_code == 202
        assert c.post("/api/reports", json={"topic": "bounds", "sections": 0}).status_code == 422
        assert c.post("/api/reports", json={"topic": "bounds", "sections": 13}).status_code == 422


def test_topic_is_stripped(client):
    r = client.post("/api/reports", json={"topic": "  quantum trends  "})
    assert r.status_code == 202
    assert r.json()["topic"] == "quantum trends"
    task = _wait_task(client, r.json()["task_id"], "completed")
    assert task["topic"] == "quantum trends"


def test_probe_model_status_success_and_failure(monkeypatch):
    settings = Settings(
        base_url="http://model.test/v1",
        model="DeepSeek-V4.1-Flash-1214",
        api_key="key",
        health_probe_timeout_s=2,
    )

    class FakeResp:
        def __init__(self, ids):
            self._ids = ids

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"id": i} for i in self._ids]}

    monkeypatch.setattr(
        app_module.requests,
        "get",
        lambda url, headers=None, timeout=None: FakeResp(["DeepSeek-V4.1-Flash-1214"]),
    )
    probe = app_module._probe_model_status(settings)
    assert probe["status"] == "ok"
    assert probe["reachable"] is True
    assert probe["model_served"] is True

    def failing_get(*args, **kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(app_module.requests, "get", failing_get)
    probe = app_module._probe_model_status(settings)
    assert probe["status"] == "degraded"
    assert probe["reachable"] is False
    assert "ConnectionError" in probe["detail"]


def test_health_reports_degraded_when_model_unreachable(client, monkeypatch):
    def degraded_probe(settings: Settings) -> dict:
        return {
            "status": "degraded",
            "reachable": False,
            "model_served": False,
            "detail": "ConnectionError: down",
            "base_url": settings.base_url,
            "fallback_configured": False,
        }

    monkeypatch.setattr(app_module, "_probe_model_status", degraded_probe)
    body = client.get("/api/health").json()
    assert body["status"] == "degraded"
    assert body["llm_reachable"] is False
    assert body["model_served"] is False
    assert "ConnectionError" in body["llm_detail"]


def test_post_returns_202_and_task_completes(client):
    r = client.post("/api/reports", json={"topic": "quantum computing trends", "sections": 5})
    assert r.status_code == 202
    task_id = r.json()["task_id"]
    assert r.json()["status"] == "queued"

    task = _wait_task(client, task_id, "completed")
    assert task["status"] == "completed"
    assert task["topic"] == "quantum computing trends"
    assert task["report_id"] is not None
    assert task["sections_done"] == 5
    assert task["sections_total"] == 5
    assert any("completed" in line for line in task["log"])


def test_task_response_shape(client):
    task_id = client.post("/api/reports", json={"topic": "shape test"}).json()["task_id"]
    task = client.get(f"/api/tasks/{task_id}").json()
    for key in (
        "task_id", "topic", "status", "created_at", "started_at", "finished_at",
        "phase", "sections_done", "sections_total", "log", "report_id", "error",
    ):
        assert key in task
    _wait_task(client, task_id, "completed")


def test_unknown_task_404(client):
    assert client.get("/api/tasks/nope").status_code == 404


def test_worker_failure_marks_task_failed(tmp_path, monkeypatch):
    settings = Settings(db_path=str(tmp_path / "api.db"), out_dir=str(tmp_path / "out"))
    monkeypatch.setattr(app_module, "_worker", _fake_worker_factory(fail=True))
    with TestClient(create_app(settings)) as c:
        task_id = c.post("/api/reports", json={"topic": "failing run"}).json()["task_id"]
        task = _wait_task(c, task_id, "failed")
        assert "FakeError" in task["error"]
        assert task["report_id"] is None


def test_queue_limit_returns_429(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "api.db"),
        out_dir=str(tmp_path / "out"),
        max_queued_runs=0,  # reject everything
    )
    monkeypatch.setattr(app_module, "_worker", _fake_worker_factory())
    with TestClient(create_app(settings)) as c:
        r = c.post("/api/reports", json={"topic": "overflow test"})
        assert r.status_code == 429
        assert "Retry-After" in r.headers


def test_review_queue_limit_returns_429(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "review.db"),
        out_dir=str(tmp_path / "review-out"),
        max_queued_runs=0,
    )
    monkeypatch.setattr(app_module, "_probe_model_status", _stub_probe)
    app = create_app(settings)
    _install_awaiting_task(app, "review-overflow")
    fake_graph = _FakeReviewGraph({"report_id": 7})
    app.state.graphs["review-overflow"] = (
        fake_graph,
        {"configurable": {"thread_id": "review-overflow"}},
    )
    with TestClient(app) as c:
        r = c.post("/api/tasks/review-overflow/review", json={"action": "approve"})
        assert r.status_code == 429
        assert "Retry-After" in r.headers
        assert app.state.tasks["review-overflow"]["status"] == "awaiting_review"
        assert fake_graph.resumes == []


def test_multiple_posts_get_distinct_task_ids(client):
    ids = {client.post("/api/reports", json={"topic": f"topic {i}"}).json()["task_id"] for i in range(3)}
    assert len(ids) == 3
    for task_id in ids:
        _wait_task(client, task_id, "completed")


# ---------------------------------------------------------------------------
# Persisted reports
# ---------------------------------------------------------------------------


def test_report_detail_includes_token_usage(client, app_env):
    store = ReportStore(app_env.db_path)
    rid = store.save_report(
        {
            "topic": "tokens",
            "title": "Tokens",
            "markdown": "# Tokens",
            "token_usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "created_at": "2026-01-01T00:00:00",
        }
    )
    store.close()

    detail = client.get(f"/api/reports/{rid}").json()
    assert detail["token_usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
    }
    rows = client.get("/api/reports").json()["reports"]
    row = next(r for r in rows if r["id"] == rid)
    assert row["token_usage"]["total_tokens"] == 15


def test_report_detail_includes_sota_metadata(client, app_env):
    store = ReportStore(app_env.db_path)
    rid = store.save_report(
        {
            "topic": "metadata",
            "title": "Metadata Report",
            "markdown": "# Metadata",
            "model": "DeepSeek-V4.1-Flash-1214",
            "revision_rounds": 1,
            "claim_audit": {"metrics": {"evidence_coverage": 0.8}, "issues": []},
            "report_evaluation": {"score": 8.4, "rubric": {"score": 8.4}},
            "retrieval_trace": {"fetch_count": 4, "sections": []},
            "settings_snapshot": {"model": "DeepSeek-V4.1-Flash-1214"},
            "review_metadata": {"action": "edit", "edited_indices": [0]},
            "created_at": "2026-01-01T00:00:00",
        }
    )
    store.close()
    detail = client.get(f"/api/reports/{rid}").json()
    assert detail["model"] == "DeepSeek-V4.1-Flash-1214"
    assert detail["revision_rounds"] == 1
    assert detail["claim_audit"]["metrics"]["evidence_coverage"] == 0.8
    assert detail["report_evaluation"]["rubric"]["score"] == 8.4
    assert detail["retrieval_trace"]["fetch_count"] == 4
    assert detail["settings_snapshot"]["model"] == "DeepSeek-V4.1-Flash-1214"
    assert detail["review_metadata"]["action"] == "edit"
    assert detail["review_metadata"]["edited_indices"] == [0]
    summary = next(
        r for r in client.get("/api/reports").json()["reports"] if r["id"] == rid
    )
    assert summary["model"] == "DeepSeek-V4.1-Flash-1214"
    assert summary["revision_rounds"] == 1
    assert "claim_audit" not in summary


def test_report_list_and_detail(client):
    task_id = client.post("/api/reports", json={"topic": "library topic"}).json()["task_id"]
    task = _wait_task(client, task_id, "completed")
    report_id = task["report_id"]

    r = client.get("/api/reports", params={"limit": 10})
    assert r.status_code == 200
    rows = r.json()["reports"]
    assert any(row["id"] == report_id for row in rows)
    row = next(row for row in rows if row["id"] == report_id)
    assert row["title"] == "Fake Report for library topic"
    assert row["section_count"] == 5
    assert "markdown" not in row  # summary rows are lightweight

    detail = client.get(f"/api/reports/{report_id}").json()
    assert detail["markdown"].startswith("# Fake Report")
    assert detail["html"] == "<html><body>fake</body></html>"
    assert detail["sections"][0]["heading"] == "S1"
    assert detail["sources"][0]["url"] == "https://x"
    assert detail["errors"] == []


def test_download_md_from_file_and_db(client, tmp_path):
    task_id = client.post("/api/reports", json={"topic": "download test"}).json()["task_id"]
    report_id = _wait_task(client, task_id, "completed")["report_id"]

    # file on disk -> FileResponse
    r = client.get(f"/api/reports/{report_id}/download", params={"format": "md"})
    assert r.status_code == 200
    assert "text/markdown" in r.headers["content-type"]
    assert "fake-report.md" in r.headers.get("content-disposition", "")
    assert "# Fake Report" in r.text

    # delete the file -> served from the database copy
    md_path = tmp_path / "out" / "fake-report.md"
    md_path.unlink()
    r2 = client.get(f"/api/reports/{report_id}/download", params={"format": "md"})
    assert r2.status_code == 200
    assert "# Fake Report" in r2.text

    # html has no file on disk but the DB has the content -> 200 from DB
    r3 = client.get(f"/api/reports/{report_id}/download", params={"format": "html"})
    assert r3.status_code == 200
    assert r3.headers.get("content-security-policy") == REPORT_HTML_CSP
    assert "<html><body>fake" in r3.text


def test_download_html_file_sets_content_security_policy(client, app_env, tmp_path):
    store = ReportStore(app_env.db_path)
    html_file = tmp_path / "out" / "csp-report.html"
    html_file.parent.mkdir(parents=True, exist_ok=True)
    html_file.write_text("<html><body>safe html</body></html>", encoding="utf-8")
    rid = store.save_report(
        {
            "topic": "csp topic",
            "title": "CSP Report",
            "html": "<html><body>safe html</body></html>",
            "html_path": str(html_file),
            "filename_html": "csp-report.html",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00",
        }
    )
    store.close()

    r = client.get(f"/api/reports/{rid}/download", params={"format": "html"})
    assert r.status_code == 200
    assert r.headers.get("content-security-policy") == REPORT_HTML_CSP
    assert "attachment" in r.headers.get("content-disposition", "")
    assert "csp-report.html" in r.headers.get("content-disposition", "")


def test_download_missing_content_404(client, app_env):
    """A row with neither file nor stored content -> 404."""
    store = ReportStore(app_env.db_path)
    rid = store.save_report({"topic": "empty", "title": "Empty", "created_at": "2026-01-01T00:00:00"})
    store.close()
    assert client.get(f"/api/reports/{rid}/download").status_code == 404
    assert client.get(f"/api/reports/{rid}/download", params={"format": "html"}).status_code == 404


def test_download_bad_format_422(client):
    task_id = client.post("/api/reports", json={"topic": "fmt test"}).json()["task_id"]
    report_id = _wait_task(client, task_id, "completed")["report_id"]
    assert client.get(f"/api/reports/{report_id}/download", params={"format": "pdf"}).status_code == 422


def test_delete_report_removes_row_and_file(client, tmp_path):
    task_id = client.post("/api/reports", json={"topic": "delete me"}).json()["task_id"]
    report_id = _wait_task(client, task_id, "completed")["report_id"]
    md_file = tmp_path / "out" / "fake-report.md"
    assert md_file.is_file()

    r = client.delete(f"/api/reports/{report_id}")
    assert r.status_code == 200
    assert r.json()["deleted"] is True
    assert not md_file.is_file()  # file removed too
    assert client.get(f"/api/reports/{report_id}").status_code == 404
    assert client.delete(f"/api/reports/{report_id}").status_code == 404


def test_unknown_report_404(client):
    assert client.get("/api/reports/99999").status_code == 404
    assert client.delete("/api/reports/99999").status_code == 404
    assert client.get("/api/reports/99999/download").status_code == 404


def _install_awaiting_task(app, task_id: str = "review-task") -> dict:
    task = app_module._new_task(task_id, "review topic")
    task["status"] = "awaiting_review"
    task["started_at"] = "now"
    task["phase"] = "review"
    task["sections_total"] = 1
    task["sections_done"] = 1
    app.state.tasks[task_id] = task
    return task


class _FakeReviewGraph:
    def __init__(self, values: dict):
        self.values = values
        self.resumes: list[dict] = []

    def invoke(self, command, cfg):
        self.resumes.append(command.resume)

    def stream(self, inp, cfg, stream_mode=None):
        self.resumes.append(getattr(inp, "resume", inp))
        return iter(())

    def get_state(self, cfg):
        return SimpleNamespace(values=self.values)


def test_review_validation(client):
    assert client.post("/api/tasks/unknown/review", json={"action": "bogus"}).status_code == 422
    assert client.post(
        "/api/tasks/unknown/review",
        json={"action": "edit", "sections": [{"index": -1, "body": "x"}]},
    ).status_code == 422
    assert client.post(
        "/api/tasks/unknown/review",
        json={"action": "edit", "sections": [{"index": 0, "body": ""}]},
    ).status_code == 422
    assert client.post(
        "/api/tasks/unknown/review",
        json={"action": "edit", "sections": [{"index": 0, "body": "   "}]},
    ).status_code == 422


def test_review_approve_completes_task(client):
    app = client.app
    _install_awaiting_task(app, "approve-task")
    fake_graph = _FakeReviewGraph({"report_id": 7, "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
    app.state.graphs["approve-task"] = (fake_graph, {"configurable": {"thread_id": "approve-task"}})

    r = client.post("/api/tasks/approve-task/review", json={"action": "approve", "feedback": "ok"})
    assert r.status_code == 200
    assert r.json()["status"] == "queued"
    task = _wait_task(client, "approve-task", "completed")
    assert task["report_id"] == 7
    assert task["token_usage"]["total_tokens"] == 5
    assert fake_graph.resumes == [{"action": "approve", "feedback": "ok"}]
    assert "approve-task" not in app.state.graphs


def test_review_reject_resumes_graph_and_fails_task(client):
    app = client.app
    task = _install_awaiting_task(app, "reject-task")
    fake_graph = _FakeReviewGraph({"review_rejected": True, "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    app.state.graphs["reject-task"] = (fake_graph, {"configurable": {"thread_id": "reject-task"}})

    r = client.post("/api/tasks/reject-task/review", json={"action": "reject", "feedback": "bad"})
    assert r.status_code == 200
    assert r.json()["status"] == "queued"
    task = _wait_task(client, "reject-task", "failed")
    assert fake_graph.resumes == [{"action": "reject", "feedback": "bad"}]
    assert task["status"] == "failed"
    assert task["error"] == "Rejected by reviewer"
    assert task["token_usage"]["total_tokens"] == 2
    assert "reject-task" not in app.state.graphs


def test_review_edit_resumes_with_section_bodies(client):
    app = client.app
    _install_awaiting_task(app, "edit-task")
    fake_graph = _FakeReviewGraph(
        {
            "report_id": 8,
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }
    )
    app.state.graphs["edit-task"] = (
        fake_graph,
        {"configurable": {"thread_id": "edit-task"}},
    )

    decision = {
        "action": "edit",
        "feedback": "tighten wording",
        "sections": [{"index": 0, "body": "  reviewer-edited body  "}],
    }
    expected = {
        "action": "edit",
        "feedback": "tighten wording",
        "sections": [{"index": 0, "body": "reviewer-edited body"}],
    }
    r = client.post("/api/tasks/edit-task/review", json=decision)
    assert r.status_code == 200
    assert r.json()["status"] == "queued"
    task = _wait_task(client, "edit-task", "completed")
    assert task["report_id"] == 8
    assert fake_graph.resumes == [expected]


def test_review_approve_with_section_edits_resumes_with_sections(client):
    app = client.app
    _install_awaiting_task(app, "approve-edit-task")
    fake_graph = _FakeReviewGraph(
        {
            "report_id": 9,
            "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
        }
    )
    app.state.graphs["approve-edit-task"] = (
        fake_graph,
        {"configurable": {"thread_id": "approve-edit-task"}},
    )
    decision = {
        "action": "approve",
        "feedback": "one edit",
        "sections": [{"index": 0, "body": "approved new body"}],
    }
    r = client.post("/api/tasks/approve-edit-task/review", json=decision)
    assert r.status_code == 200
    assert r.json()["status"] == "queued"
    task = _wait_task(client, "approve-edit-task", "completed")
    assert task["report_id"] == 9
    assert fake_graph.resumes == [decision]


def test_task_response_exposes_final_review_payload(client):
    app = client.app
    task = _install_awaiting_task(app, "payload-task")
    payload = {
        "type": "final_report_review",
        "stage": "final",
        "message": "Final review: evaluated report ready.",
        "outline": {"report_title": "T", "sections": []},
        "sections": [{"heading": "1. A", "body": "body", "index": 0}],
        "summary": "Executive summary.",
        "report_evaluation": {
            "score": 7.2,
            "min_score": 7.0,
            "llm_score": 8.0,
            "issues": [],
            "revise_sections": [],
            "needs_revision": False,
            "revision_rounds": 1,
        },
        "revision_rounds": 1,
        "claim_audit_summary": {
            "metrics": {"evidence_coverage": 0.7},
            "issues": [],
            "semantic_status": "llm",
        },
    }
    task["review_payload"] = payload
    r = client.get("/api/tasks/payload-task")
    assert r.status_code == 200
    assert r.json()["review_payload"] == payload


def test_worker_waits_for_final_review_with_evaluated_payload(tmp_path, monkeypatch):
    settings = Settings(db_path="", out_dir=str(tmp_path / "review-out"))
    app = create_app(settings)
    app.state.tasks["final-review-worker"] = app_module._new_task(
        "final-review-worker", "topic"
    )
    payload = {
        "type": "final_report_review",
        "stage": "final",
        "message": "Final review: evaluated report ready.",
        "outline": {"report_title": "T", "sections": []},
        "sections": [{"heading": "1. A", "body": "body", "index": 0}],
        "summary": "Executive summary.",
        "report_evaluation": {"score": 7.2, "min_score": 7.0},
        "revision_rounds": 1,
        "claim_audit_summary": {
            "metrics": {"evidence_coverage": 0.7},
            "issues": [],
            "semantic_status": "llm",
        },
    }
    seen_interactive = []

    class FakeInterruptGraph:
        def stream(self, inp, cfg, stream_mode=None):
            yield {
                "research": {
                    "research_brief": "brief",
                    "sources": [],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 2,
                        "total_tokens": 3,
                    },
                }
            }
            yield {"__interrupt__": [SimpleNamespace(value=payload)]}

        def get_state(self, cfg):
            return SimpleNamespace(values={})

    def fake_build(s, interactive=False):
        seen_interactive.append(interactive)
        return FakeInterruptGraph()

    monkeypatch.setattr(app_module, "build_report_graph", fake_build)
    app_module._worker(
        app, "final-review-worker", "topic", None, None, True
    )

    task = app.state.tasks["final-review-worker"]
    assert seen_interactive == [True]
    assert task["status"] == "awaiting_review"
    assert task["phase"] == "review"
    assert task["review_payload"] == payload
    assert task["token_usage"]["total_tokens"] == 3
    assert "final-review-worker" in app.state.graphs


def test_out_dir_traversal_rejected(client):
    assert client.post(
        "/api/reports",
        json={"topic": "traversal", "out_dir": "../escape"},
    ).status_code == 400
    assert client.post(
        "/api/reports",
        json={"topic": "absolute outside", "out_dir": "/tmp/evil-out"},
    ).status_code == 400


def test_api_token_auth(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "auth.db"),
        out_dir=str(tmp_path / "auth-out"),
        api_token="secret-token",
    )
    monkeypatch.setattr(app_module, "_worker", _fake_worker_factory())
    monkeypatch.setattr(app_module, "_probe_model_status", _stub_probe)
    auth = {"Authorization": "Bearer secret-token"}
    with TestClient(create_app(settings)) as c:
        assert c.get("/api/health").status_code == 200
        assert c.post("/api/reports", json={"topic": "auth topic"}).status_code == 401
        r = c.post("/api/reports", json={"topic": "auth topic"}, headers=auth)
        assert r.status_code == 202
        task_id = r.json()["task_id"]
        _wait_task(c, task_id, "completed", headers=auth)
        assert c.get("/api/reports").status_code == 401
        assert c.get("/api/reports", headers=auth).status_code == 200
        assert c.get("/api/reports", headers={"X-API-Token": "secret-token"}).status_code == 200


def test_cors_disabled_by_default(client):
    r = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") is None


def test_download_and_delete_do_not_escape_out_dir(client, app_env, tmp_path):
    outside = tmp_path / "outside-secret.md"
    outside.write_text("SECRET FILE CONTENT", encoding="utf-8")
    store = ReportStore(app_env.db_path)
    rid = store.save_report(
        {
            "topic": "containment",
            "title": "Containment",
            "markdown": "DB SAFE CONTENT",
            "md_path": str(outside),
            "html_path": "",
            "filename_md": "outside-secret.md",
            "created_at": "2026-01-01T00:00:00",
        }
    )
    store.close()

    r = client.get(f"/api/reports/{rid}/download", params={"format": "md"})
    assert r.status_code == 200
    assert "DB SAFE CONTENT" in r.text
    assert "SECRET FILE CONTENT" not in r.text

    rdel = client.delete(f"/api/reports/{rid}")
    assert rdel.status_code == 200
    assert outside.is_file()  # file outside configured out_dir must not be unlinked


def test_queue_limit_counts_queued_tasks_not_running(tmp_path, monkeypatch):
    settings = Settings(
        db_path=str(tmp_path / "q.db"),
        out_dir=str(tmp_path / "qout"),
        max_concurrent_runs=2,
        max_queued_runs=2,
    )

    def noop_worker(app, task_id, topic, sections, out_dir, interactive=False):
        return

    monkeypatch.setattr(app_module, "_worker", noop_worker)
    with TestClient(create_app(settings)) as c:
        assert c.post("/api/reports", json={"topic": "queue one"}).status_code == 202
        assert c.post("/api/reports", json={"topic": "queue two"}).status_code == 202
        assert c.post("/api/reports", json={"topic": "queue three"}).status_code == 429


def test_stale_tasks_and_graphs_pruned(client):
    app = client.app
    app.state.settings.task_ttl_seconds = 60
    old = app_module._new_task("old-task", "old topic")
    old["status"] = "completed"
    old["finished_at"] = "2000-01-01T00:00:00"
    app.state.tasks["old-task"] = old
    app.state.graphs["old-task"] = (object(), {})
    task_id = client.post("/api/reports", json={"topic": "prune trigger"}).json()["task_id"]
    _wait_task(client, task_id, "completed")
    assert "old-task" not in app.state.tasks
    assert "old-task" not in app.state.graphs


def test_stale_awaiting_review_task_pruned_on_read(client):
    app = client.app
    app.state.settings.task_ttl_seconds = 60
    old = app_module._new_task("await-old", "old review topic")
    old["status"] = "awaiting_review"
    old["started_at"] = "2000-01-01T00:00:00"
    app.state.tasks["await-old"] = old
    app.state.graphs["await-old"] = (object(), {})
    assert client.get("/api/tasks/await-old").status_code == 404
    assert "await-old" not in app.state.tasks
    assert "await-old" not in app.state.graphs


def test_stored_task_cap_covers_awaiting_review(client):
    app = client.app
    app.state.settings.max_stored_tasks = 2
    app.state.settings.task_ttl_seconds = 0
    for tid, status, ts in (
        ("old-done", "completed", "2000-01-01T00:00:00"),
        ("old-review", "awaiting_review", "2001-01-01T00:00:00"),
        ("mid-done", "completed", "2002-01-01T00:00:00"),
        ("new-done", "completed", "2030-01-01T00:00:00"),
    ):
        task = app_module._new_task(tid, tid)
        task["status"] = status
        task["finished_at"] = ts if status == "completed" else None
        task["started_at"] = ts
        task["created_at"] = ts
        app.state.tasks[tid] = task
        app.state.graphs[tid] = (object(), {})
    client.get("/api/health")
    assert len(app.state.tasks) == 2
    assert "old-done" not in app.state.tasks
    assert "old-review" not in app.state.tasks
    assert "new-done" in app.state.tasks


class _FakePipelineGraph:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def stream(self, inp, cfg, stream_mode=None):
        if self.fail:
            raise RuntimeError("boom")
        yield {"research": {"research_brief": "brief", "sources": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}}}
        yield {"persist_report": {"report_id": 9}}

    def get_state(self, cfg):
        return SimpleNamespace(values={})


def test_worker_removes_graph_and_tracks_active_runs(tmp_path, monkeypatch):
    settings = Settings(db_path="", out_dir=str(tmp_path / "wout"), max_concurrent_runs=2)
    app = create_app(settings)

    app.state.tasks["w1"] = app_module._new_task("w1", "topic")
    monkeypatch.setattr(app_module, "build_report_graph", lambda s, interactive=False: _FakePipelineGraph())
    app_module._worker(app, "w1", "topic", None, None, False)
    assert app.state.tasks["w1"]["status"] == "completed"
    assert app.state.tasks["w1"]["report_id"] == 9
    assert "w1" not in app.state.graphs
    assert app.state.active_runs == 0

    app.state.tasks["w2"] = app_module._new_task("w2", "topic2")
    monkeypatch.setattr(app_module, "build_report_graph", lambda s, interactive=False: _FakePipelineGraph(fail=True))
    app_module._worker(app, "w2", "topic2", None, None, False)
    assert app.state.tasks["w2"]["status"] == "failed"
    assert "boom" in app.state.tasks["w2"]["error"]
    assert "w2" not in app.state.graphs
    assert app.state.active_runs == 0


def test_real_worker_propagates_server_settings_and_interactive_review(tmp_path, monkeypatch):
    """The worker must run with the server Settings, not fresh env defaults."""
    settings = Settings(
        db_path=str(tmp_path / "prop.db"),
        out_dir=str(tmp_path / "prop-out"),
        model="CustomModel",
        base_url="http://custom/v1",
        target_sections=7,
        interactive_review=True,
        max_research_steps=41,
        section_retrieval_queries=2,
    )
    app = create_app(settings)
    app.state.tasks["prop"] = app_module._new_task("prop", "topic")
    seen = {}

    class FakeGraph:
        def stream(self, inp, cfg, stream_mode=None):
            yield {
                "research": {
                    "research_brief": "brief",
                    "sources": [],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 2,
                        "total_tokens": 3,
                    },
                }
            }

    def fake_build(s, interactive=False):
        seen.update(
            model=s.model,
            base_url=s.base_url,
            target_sections=s.target_sections,
            interactive=interactive,
            max_research_steps=s.max_research_steps,
            section_retrieval_queries=s.section_retrieval_queries,
            out_dir=s.out_dir,
            db_path=s.db_path,
        )
        return FakeGraph()

    monkeypatch.setattr(app_module, "build_report_graph", fake_build)
    app_module._worker(app, "prop", "topic", 6, "custom-out", False)

    assert seen["model"] == "CustomModel"
    assert seen["base_url"] == "http://custom/v1"
    assert seen["target_sections"] == 6
    assert seen["interactive"] is True
    assert seen["max_research_steps"] == 41
    assert seen["section_retrieval_queries"] == 2
    assert seen["db_path"] == str(tmp_path / "prop.db")
    assert Path(seen["out_dir"]).resolve() == (
        Path(tmp_path / "prop-out") / "custom-out"
    ).resolve()
    assert app.state.tasks["prop"]["status"] == "completed"
    assert app.state.active_runs == 0


def test_endpoint_passes_request_overrides_to_worker(tmp_path, monkeypatch):
    """The API endpoint forwards sections/out_dir to the worker."""
    seen = {}

    def capture_worker(app, task_id, topic, sections, out_dir, interactive=False):
        seen["sections"] = sections
        seen["out_dir"] = out_dir
        seen["db"] = app.state.settings.db_path
        task = app.state.tasks[task_id]
        task["status"] = "completed"
        task["finished_at"] = "now"

    settings = Settings(
        db_path=str(tmp_path / "cap.db"),
        out_dir=str(tmp_path / "default-out"),
    )
    monkeypatch.setattr(app_module, "_worker", capture_worker)
    with TestClient(create_app(settings)) as c:
        c.post(
            "/api/reports",
            json={"topic": "capture test", "sections": 6, "out_dir": "custom-out"},
        ).json()
        time.sleep(0.1)
    assert seen["sections"] == 6
    assert seen["out_dir"] == "custom-out"
    assert seen["db"] == str(tmp_path / "cap.db")
