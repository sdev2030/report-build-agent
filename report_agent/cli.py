"""Command-line interface: `python -m report_agent "<topic>" [options]`."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import Settings
from .graph import build_report_graph

_PHASES = {
    "research": "[1/6] RESEARCH - ReAct agent with web tools",
    "plan_outline": "[2/6] OUTLINE",
    "write_section": "[3/6] SECTIONS (written in parallel)",
    "synthesize_summary": "[4/6] EXECUTIVE SUMMARY",
    "compile_report": "[5/6] COMPILE & WRITE FILES",
    "persist_report": "[6/6] PERSIST (database)",
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="report-agent",
        description=(
            "Research a topic and compile a professional report using a local "
            "LLM (SGLang OpenAI-compatible endpoint)."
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
        help="OpenAI-compatible endpoint (default: local SGLang)",
    )
    p.add_argument("--model", default=None, help="model id served at the endpoint")
    p.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="recursion limit for the ReAct research agent",
    )
    p.add_argument("--no-html", action="store_true", help="skip HTML rendering")
    p.add_argument("--quiet", action="store_true", help="suppress progress output")
    return p


def _announce(node: str, update: dict, quiet: bool) -> None:
    if quiet:
        return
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
        print(_PHASES.get(node, f"[..] {node}"))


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

    graph = build_report_graph(settings)

    if not args.quiet:
        print(f"Report Agent v{__version__} | model {settings.model} @ {settings.base_url}")
        print(f"Topic: {args.topic}")
        print(_PHASES["research"], flush=True)

    cfg = {"configurable": {"thread_id": "cli"}}
    try:
        for chunk in graph.stream({"topic": args.topic}, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                _announce(node, update, args.quiet)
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
    return 0 if paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
