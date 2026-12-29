"""Tests for robust JSON extraction from LLM output."""

from __future__ import annotations

from report_agent.json_utils import extract_json


def test_extract_json_plain_and_fenced():
    assert extract_json('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}
    assert extract_json('prose\n```json\n{"a": 1}\n```\ntail') == {"a": 1}


def test_extract_json_repairs_trailing_commas():
    assert extract_json('{"a": 1, "b": [2, 3,]}') == {"a": 1, "b": [2, 3]}


def test_extract_json_balanced_scan_with_prose():
    assert extract_json('Here is the result: {"x": {"y": 2}} done') == {"x": {"y": 2}}


def test_extract_json_returns_none_for_unusable_text():
    assert extract_json("no json here") is None
    assert extract_json("") is None
    assert extract_json(None) is None
