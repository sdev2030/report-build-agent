"""Shared token-usage helpers (LLM metadata extraction and accumulation)."""

from __future__ import annotations

from typing import Any

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def usage_of(message: Any) -> dict:
    """Extract token-usage metadata from an LLM response message."""
    meta = getattr(message, "usage_metadata", None) or {}
    return {
        "prompt_tokens": int(meta.get("input_tokens") or 0),
        "completion_tokens": int(meta.get("output_tokens") or 0),
        "total_tokens": int(meta.get("total_tokens") or 0),
    }


def add_usage(acc: dict, usage: dict) -> dict:
    """Add a usage dict into an accumulator, returning the accumulator."""
    for key in USAGE_KEYS:
        acc[key] = int(acc.get(key, 0) or 0) + int(usage.get(key, 0) or 0)
    return acc


def zero_usage() -> dict:
    """Return a fresh zeroed token-usage accumulator."""
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def merge_usage(left: dict | None, right: dict | None) -> dict:
    """Reducer that sums token-usage counters across parallel tasks."""
    merged = dict(left or {})
    for key, val in (right or {}).items():
        merged[key] = merged.get(key, 0) + int(val or 0)
    return merged
