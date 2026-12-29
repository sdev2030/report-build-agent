"""Shared web boilerplate filtering for fetched pages and evidence quotes."""

from __future__ import annotations

import re

WEB_BOILERPLATE_RE = re.compile(
    r"^(skip to|sign in|log in|subscribe|advertisement|accept (all )?cookies|"
    r"cookie (policy|notice)|privacy policy|terms of (use|service)|follow us|"
    r"share this|all rights reserved|menu|home|search|newsletter)$",
    re.IGNORECASE,
)
