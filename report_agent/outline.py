"""Outline planning helpers: validated outline models and fallback outline."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import Settings
from .headings import strip_heading_number as _strip_heading_number


def _default_section_queries(topic: str, heading: str, objective: str = "") -> list[str]:
    """Deterministic fallback retrieval queries for a section."""
    topic = (topic or "").strip() or "report topic"
    clean_heading = _strip_heading_number(heading) or topic
    queries = [f"{topic} {clean_heading}".strip()]
    objective = (objective or "").strip()
    if objective:
        queries.append(f"{topic} {objective[:120]}".strip())
    queries.append(f"{topic} {clean_heading} data evidence latest developments".strip())
    return queries


def fallback_outline(topic: str, n: int) -> dict:
    """Deterministic outline used when LLM outline generation fails."""
    pool = [
        {
            "objective": "Explain what the topic is and why it matters now.",
            "key_points": [
                "A clear, concise definition",
                "Historical context and how things got to the current state",
                "Who the key stakeholders are",
                "What problem or opportunity it addresses",
            ],
        },
        {
            "objective": "Build the reader's mental model of the underlying mechanics.",
            "key_points": [
                "The fundamental principles involved",
                "Key components and how they interact",
                "A concrete example that makes it tangible",
            ],
        },
        {
            "objective": "Describe the state of the art and where things stand today.",
            "key_points": [
                "The latest important developments",
                "Notable players, products, or initiatives",
                "What has changed in the last two to three years",
            ],
        },
        {
            "objective": "Show where and why it is being used, and the effects.",
            "key_points": [
                "Primary domains of use",
                "Measurable benefits and outcomes",
                "Notable case studies or examples",
            ],
        },
        {
            "objective": "Present the honest downsides and open problems.",
            "key_points": [
                "Technical or practical constraints",
                "Economic, safety, or ethical risks",
                "Common criticisms and how strong they are",
            ],
        },
        {
            "objective": "Summarize and point to where things are heading.",
            "key_points": [
                "Likely trends over the next few years",
                "What would signal success or failure",
                "A concise wrap-up of the key takeaways",
            ],
        },
    ]
    headings = [
        "Introduction and Background",
        "Core Concepts and How It Works",
        "Current State and Key Developments",
        "Applications, Use Cases, and Impact",
        "Challenges, Risks, and Limitations",
        "Future Outlook and Conclusion",
    ]
    n = max(3, min(int(n), 12))
    while len(pool) < n:
        extra = len(pool) + 1
        pool.append(
            {
                "objective": "Cover any additional important considerations.",
                "key_points": [
                    "Notable nuances and edge cases",
                    "Secondary implications and open questions",
                ],
            }
        )
        headings.append(f"Additional Considerations {extra - 5}")
    # Always keep the introduction (0) and the outlook (last); fill the
    # middle from pool[1:-1] until we reach n sections.
    mid_count = max(0, n - 2)
    selected = sorted({0, len(pool) - 1} | set(range(1, 1 + mid_count)))
    sections = [
        {
            "heading": f"{i + 1}. {headings[s]}",
            "objective": pool[s]["objective"],
            "key_points": pool[s]["key_points"],
            "queries": _default_section_queries(topic, headings[s], pool[s]["objective"]),
        }
        for i, s in enumerate(selected)
    ]
    return {"report_title": f"{topic}: A Research Report", "sections": sections}


class OutlineSectionSpec(BaseModel):
    """Validated outline section specification (coerces loose LLM output)."""

    model_config = ConfigDict(extra="ignore")

    heading: str = Field(..., min_length=1, max_length=200)
    objective: str = Field(default="Develop this section thoroughly.", min_length=1, max_length=1000)
    key_points: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)

    @field_validator("heading", mode="before")
    @classmethod
    def _coerce_heading(cls, value: Any) -> str:
        return str(value).strip()[:200] if value is not None else ""

    @field_validator("objective", mode="before")
    @classmethod
    def _coerce_objective(cls, value: Any) -> str:
        text = str(value).strip()[:1000] if value is not None else ""
        return text or "Develop this section thoroughly."

    @field_validator("key_points", mode="before")
    @classmethod
    def _coerce_key_points(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(point).strip() for point in value if str(point).strip()]
        return []

    @field_validator("queries", mode="before")
    @classmethod
    def _coerce_queries(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            raw = [value]
        elif isinstance(value, (list, tuple)):
            raw = value
        else:
            raw = []
        queries = []
        seen = set()
        for item in raw:
            query = str(item).strip()[:200]
            if query and query.lower() not in seen:
                queries.append(query)
                seen.add(query.lower())
        return queries[:4]


class OutlineSpec(BaseModel):
    """Validated outline wrapper."""

    model_config = ConfigDict(extra="ignore")

    report_title: str = ""
    sections: list[OutlineSectionSpec] = Field(default_factory=list)

    @field_validator("report_title", mode="before")
    @classmethod
    def _coerce_title(cls, value: Any) -> str:
        return str(value).strip()[:200] if value is not None else ""


def normalize_outline(raw: Any, topic: str, settings: Settings) -> dict | None:
    """Validate/normalize a parsed outline via Pydantic; None when unusable."""
    if not isinstance(raw, dict):
        return None
    sections_raw = raw.get("sections")
    if not isinstance(sections_raw, list) or not sections_raw:
        return None

    cleaned: list[dict] = []
    for item in sections_raw:
        if not isinstance(item, dict):
            continue
        try:
            section = OutlineSectionSpec.model_validate(item)
        except ValidationError:
            continue
        cleaned.append(section.model_dump())
    if not cleaned:
        return None

    if len(cleaned) > settings.max_sections:
        cleaned = cleaned[: settings.max_sections]
    while len(cleaned) < settings.min_sections:
        idx = len(cleaned) + 1
        heading = f"{idx}. Additional Considerations"
        cleaned.append(
            {
                "heading": heading,
                "objective": "Cover any remaining important aspects of the topic.",
                "key_points": ["Notable nuances, edge cases, or secondary implications"],
                "queries": _default_section_queries(topic, heading),
            }
        )

    title = OutlineSpec.model_validate(
        {"report_title": raw.get("report_title") or ""}
    ).report_title.strip()
    if not title:
        title = f"{topic}: A Research Report"
    return {"report_title": title[:160], "sections": cleaned}
