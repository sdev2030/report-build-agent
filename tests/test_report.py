"""Hermetic tests for HTML rendering/sanitization in report_agent.report."""

from __future__ import annotations

from report_agent.report import markdown_to_html, _sanitize_html_fragment


def test_sanitizer_strips_scripts_and_dangerous_tags():
    html = _sanitize_html_fragment(
        "<h1>Title</h1><script>alert('xss')</script><iframe src='evil'></iframe>"
        "<img src='x' onerror='alert(2)'><form action='x'><input name='q'></form>"
    )
    assert "<script" not in html and "alert('xss')" not in html
    assert "<iframe" not in html and "evil" not in html
    assert "<img" not in html and "onerror" not in html
    assert "<form" not in html and "<input" not in html


def test_sanitizer_strips_event_attrs_and_unsafe_hrefs():
    html = _sanitize_html_fragment(
        '<div onclick="bad()">text</div>'
        '<a href="javascript:alert(1)">bad link</a>'
        '<a href="https://example.com" title="ok">good link</a>'
    )
    assert "onclick" not in html
    assert "javascript:" not in html
    assert "bad link" in html
    assert 'href="https://example.com"' in html
    assert 'title="ok"' in html


def test_markdown_to_html_preserves_safe_report_markup():
    md = (
        "# Report Title\n\n"
        "## Executive Summary\n\n"
        "**bold** text with [source link](https://example.com/source).\n\n"
        "```python\nprint('safe')\n```\n"
    )
    html = markdown_to_html(md, title="Report Title")
    assert "<title>Report Title</title>" in html
    assert "<h1" in html and "<h2" in html
    assert "<strong>bold</strong>" in html
    assert 'href="https://example.com/source"' in html
    assert "<pre>" in html and "<code" in html
    assert "id=" in html


def test_markdown_to_html_title_is_escaped():
    html = markdown_to_html("# Body", title="<script>Report & Co</script>")
    assert "<title>&lt;script&gt;Report &amp; Co&lt;/script&gt;</title>" in html
