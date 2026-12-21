"""Multi-query rewriting: ask the LLM for alternative phrasings, retrieve for each, fuse with RRF.

Helps with vague or oddly worded questions ("the green stuff in leaves") whose words
do not appear in the notes.
"""

from __future__ import annotations

import json
import re

REWRITE_PROMPT = """Rewrite the student's question into {n} short search queries for their lecture notes.
Use textbook terminology, expand abbreviations, and cover different angles.
Return ONLY a JSON list of strings.

Question: {question}"""


def rewrite_queries(question: str, llm, n: int = 3) -> list[str]:
    """Original question first, then up to ``n`` de-duplicated rewrites. Falls back to the original on bad output."""
    try:
        raw = llm.chat("You write search queries.", REWRITE_PROMPT.format(n=n, question=question))
        m = re.search(r"\[.*\]", raw, re.S)
        items = json.loads(m.group(0) if m else raw)
        rewrites = [q.strip() for q in items if isinstance(q, str) and q.strip()]
    except Exception:
        rewrites = []
    out: list[str] = []
    for q in [question, *rewrites]:
        if q.lower() not in {x.lower() for x in out}:
            out.append(q)
    return out[: n + 1]
