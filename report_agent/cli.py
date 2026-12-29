"""Command-line interface: `python -m report_agent "<topic>" [options]`.

Examples:
    python -m report_agent "State of solid-state batteries in 2025"
    python -m report_agent "fusion energy" --sections 6 --no-html
    python -m report_agent "quantum computing" --interactive   # pause for review
"""

from __future__ import annotations

import argparse
import sys

from langgraph.types import Command

from . import __version__
from .config import Settings
from .graph import build_report_graph

_PHASES_NON_INTERACTIVE = {
    "research": "[1/8] RESEARCH - ReAct agent with web tools",
    "plan_outline": "[2/8] OUTLINE",
    "retrieve_evidence": "[3/8] RETRIEVAL - section queries + evidence packets",
    "write_section": "[4/8] SECTIONS (written in parallel)",
    "synthesize_summary": "[5/8] EXECUTIVE SUMMARY",
    "evaluate_report": "[6/8] REPORT EVALUATOR",
    "revise_sections": "[6.5/8] REVISION - rewriting flagged sections",
    "compile_report": "[7/8] COMPILE & WRITE FILES",
    "persist_report": "[8/8] PERSIST (database)",
}

_PHASES_INTERACTIVE = {
    "research": "[1/9] RESEARCH   - ReAct agent with web tools",
    "plan_outline": "[2/9] OUTLINE    - planning section structure",
    "retrieve_evidence": "[3/9] RETRIEVAL  - section evidence packets",
    "write_section": "[4/9] SECTIONS   - writing sections (parallel)",
    "synthesize_summary": "[5/9] SUMMARY    - writing executive summary",
    "evaluate_report": "[6/9] EVALUATE   - report-level quality gate",
    "revise_sections": "[6.5/9] REVISION - rewriting flagged sections",
    "human_review": "[7/9] REVIEW     - final human review (interactive)",
    "compile_report": "[8/9] COMPILE    - assembling final report",
    "persist_report": "[9/9] PERSIST    - saving to database",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="report-agent",
        description=(
            "Research a topic and compile a professional report using a local "
            "LLM (OpenAI-compatible endpoint, default DeepSeek-V4.1)."
        ),
    )
    p.add_argument("topic", help="topic or question to research and write about")
    p.add_argument(
        "--sections",
        type=int,
        default=None,
        help=f"target number of report sections (3-8)",
    )
    p.add_argument("--out", default=None, help="output directory (default: reports/)")
    p.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible endpoint (default: local DeepSeek-V4.1 on :8888)",
    )
    p.add_argument("--model", default=None, help="model id served at the endpoint")
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="recursion limit for the ReAct research agent",
    )
    p.add_argument("--no-html", action="store_true", help="skip HTML rendering")
    p.add_argument(
        "--interactive",
        action="store_true",
        help="pause after evaluation and revisions for final human review before compile",
    )
    p.add_argument("--quiet", action="store_true", help="suppress progress output")
    return p


def _announce(node: str, update: dict, quiet: bool, interactive: bool = False) -> None:
    if quiet:
        return
    phases = _PHASES_INTERACTIVE if interactive else _PHASES_NON_INTERACTIVE
    if node == "research":
        brief = update.get("research_brief") or ""
        sources = update.get("sources") or []
        print(f"  done: research complete ({len(brief)} chars, {len(sources)} sources)\n")
    elif node == "write_section":
        sections = update.get("sections") or []
        heading = sections[0].get("heading", "") if sections else ""
        print(f"  done: {heading}")
    elif node == "persist_report":
        rid = update.get("report_id")
        if rid is not None:
            print(f"  done: stored in database (report id {rid})")
    else:
        print(phases.get(node, f"[..] {node}"))


def _resume_and_announce(
    graph, decision: dict, cfg: dict, quiet: bool, interactive: bool
) -> None:
    """Resume an interrupted graph and announce streamed node updates."""
    for chunk in graph.stream(
        Command(resume=decision), cfg, stream_mode="updates"
    ):
        if "__interrupt__" in chunk:
            continue
        for node, update in chunk.items():
            _announce(node, update, quiet, interactive)


def _interactive_review(
    payload: dict,
    cfg: dict,
    graph,
    *,
    quiet: bool = False,
    interactive: bool = False,
) -> bool:
    """Prompt the user to perform the final review of the evaluated report.

    Runs inside the worker thread after the graph has been interrupted at the
    ``human_review`` node (after summary/evaluation/revisions). Resumes the
    graph with a ``Command(resume=...)`` and streams the remaining node updates
    (compile/persist, or summary/evaluation refresh after edits). Returns True
    when the pipeline was resumed (approve/edit), False when cancelled/rejected.
    """
    if isinstance(payload, list):
        payload = {"sections": payload}
    sections = payload.get("sections") or []

    print(f"\n{'=' * 60}")
    print(f"  FINAL HUMAN REVIEW — {len(sections)} sections ready")
    print(f"{'=' * 60}")
    message = str(payload.get("message") or "").strip()
    if message:
        print(message)
    summary = str(payload.get("summary") or "").strip()
    if summary:
        summary_preview = summary[:600].replace("\n", " ")
        suffix = "..." if len(summary) > 600 else ""
        print(f"\nExecutive summary: {summary_preview}{suffix}")
    evaluation = payload.get("report_evaluation") or {}
    if isinstance(evaluation, dict) and evaluation:
        score = evaluation.get("score")
        min_score = evaluation.get("min_score")
        rounds = payload.get("revision_rounds", evaluation.get("revision_rounds", 0))
        score_text = f"{float(score):.2f}" if score is not None else "n/a"
        min_text = f"{float(min_score):.2f}" if min_score is not None else "n/a"
        print(
            f"\nQuality evaluation: {score_text}/10 (target >= {min_text}); "
            f"revision rounds: {rounds}"
        )
        llm_score = evaluation.get("llm_score")
        if llm_score is not None:
            print(f"LLM advisory score: {float(llm_score):.2f}/10")
        issues = evaluation.get("issues") or []
        if issues:
            print("Issues: " + "; ".join(str(i)[:160] for i in issues[:5]))
        flags = evaluation.get("revise_sections") or []
        if flags:
            print(f"Evaluator revision flags: {flags}")
    audit = payload.get("claim_audit_summary") or {}
    if isinstance(audit, dict) and audit:
        metrics = audit.get("metrics") or {}
        issues = audit.get("issues") or []
        issue_count = audit.get("issue_count")
        if issue_count is None:
            issue_count = len(issues)
        status = audit.get("semantic_status")
        print(
            f"\nClaim audit: semantic status={status}; issues={issue_count}; "
            f"metrics={metrics}"
        )

    for i, sec in enumerate(sections):
        body_preview = (sec.get("body") or "")[:300].replace("\n", " ")
        print(f"\n--- Section {i + 1}: {sec.get('heading', '?')} ---")
        print(f"  {body_preview}{'...' if len(sec.get('body', '')) > 300 else ''}")

    print(f"\n{'=' * 60}")
    print("  [a] Approve and compile the final report")
    print("  [e] Edit a section (enter index, then paste replacement)")
    print("  [q] Cancel / reject")
    print(f"{'=' * 60}")

    while True:
        choice = input("Decision [a/e/q]: ").strip().lower()
        if choice in ("a", "approve", ""):
            _resume_and_announce(
                graph, {"action": "approve"}, cfg, quiet, interactive
            )
            return True
        if choice in ("q", "quit", "cancel"):
            print("Aborted: review rejected, pipeline stopped.")
            graph.invoke(Command(resume={"action": "reject"}), cfg)
            return False
        if choice in ("e", "edit"):
            idx_input = input("Section index (0-based) to edit: ").strip()
            try:
                idx = int(idx_input)
            except ValueError:
                print("Invalid index, try again.")
                continue
            print(f"Paste replacement text for section {idx} (blank line to finish):")
            lines: list[str] = []
            while True:
                line = input()
                if line.strip() == "":
                    break
                lines.append(line)
            new_body = "\n".join(lines).strip()
            _resume_and_announce(
                graph,
                {
                    "action": "edit",
                    "sections": [{"index": idx, "body": new_body}] if new_body else [],
                },
                cfg,
                quiet,
                interactive,
            )
            return True
        print("Invalid choice. Enter a, e, or q.")


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:  # noqa: BLE001 - non-tty/odd stream
        pass
    args = build_parser().parse_args(argv)

    settings = Settings()
    if args.sections is not None:
        settings.target_sections = max(
            settings.min_sections, min(settings.max_sections, args.sections)
        )
    if args.out:
        settings.out_dir = args.out
    if args.base_url:
        settings.base_url = args.base_url
    if args.model:
        settings.model = args.model
    if args.max_steps is not None:
        settings.max_research_steps = args.max_steps
    if args.no_html:
        settings.also_html = False

    interactive = args.interactive or settings.interactive_review
    graph = build_report_graph(settings, interactive=interactive)

    if not args.quiet:
        phases = _PHASES_INTERACTIVE if interactive else _PHASES_NON_INTERACTIVE
        print(f"Report Agent v{__version__} | model {settings.model} @ {settings.base_url}")
        print(f"Topic: {args.topic}")
        print(phases["research"], flush=True)

    cfg = {"configurable": {"thread_id": "cli"}}
    try:
        for chunk in graph.stream({"topic": args.topic}, cfg, stream_mode="updates"):
            if "__interrupt__" in chunk:
                interrupt_val = chunk["__interrupt__"][0].value
                resumed = _interactive_review(
                    interrupt_val,
                    cfg,
                    graph,
                    quiet=args.quiet,
                    interactive=interactive,
                )
                if not resumed:
                    print("Report cancelled during human review.", file=sys.stderr)
                    return 2
                break
            for node, update in chunk.items():
                _announce(node, update, args.quiet, interactive)
    except KeyboardInterrupt:
        print("\nInterrupted - no report written.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\nPipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    final: dict = {}
    try:
        final = graph.get_state(cfg).values or {}
    except Exception:  # noqa: BLE001 - best effort
        pass

    paths = final.get("output_paths") or []
    report_id = final.get("report_id")
    usage = final.get("usage") or {}
    if not args.quiet:
        print()
        if paths:
            print("Report written to:")
            for p in paths:
                print(f"  - {p}")
        else:
            print("No report file was produced - check the notes above.", file=sys.stderr)
        if report_id is not None:
            print(f"Persisted as report id {report_id} in {settings.db_path}")
        if usage.get("total_tokens"):
            print(
                f"\nToken usage: {usage['prompt_tokens']:,} prompt + "
                f"{usage['completion_tokens']:,} completion = "
                f"{usage['total_tokens']:,} total"
            )
    return 0 if paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
