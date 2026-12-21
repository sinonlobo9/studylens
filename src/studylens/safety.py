"""Lightweight input checks: block likely personal data and oversized inputs before they reach an LLM."""

from __future__ import annotations

import re

MAX_CHARS = 4000
PATTERNS = {
    "a card number": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "a US social security number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "an email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "a password": re.compile(r"\bpassword\s*[:=]\s*\S+", re.I),
}


def safety_filter(text: str) -> tuple[bool, str]:
    """Return (allowed, message)."""
    if not text.strip():
        return False, "Please enter a question."
    if len(text) > MAX_CHARS:
        return False, f"Please keep questions under {MAX_CHARS} characters."
    for what, pat in PATTERNS.items():
        if pat.search(text):
            return False, f"Your message looks like it contains {what}. Please remove it and try again."
    return True, ""
