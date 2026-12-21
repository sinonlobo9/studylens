"""One entry point used by the Streamlit app, the API and the evaluation: retrieve -> prompt -> generate -> validate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from .config import settings
from .llm.router import ChatLLM
from .prompts import INSUFFICIENT, Mode, get_prompt
from .rag.query import rewrite_queries
from .rag.retrieve import HybridRetriever, RetrievalResult, format_context, retrieve_multi
from .safety import safety_filter
from .tracing import Trace

CITATION = re.compile(r"\[source:\s*([^\]]+?)\]")


@dataclass
class Answer:
    text: str
    mode: str
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    structured: dict | None = None
    grounded: bool = True
    blocked: str | None = None
    latency_ms: dict = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    trace_id: str | None = None


def check_citations(text: str, retrieved: list[str]) -> tuple[list[str], list[str]]:
    cited = list(dict.fromkeys(c.strip() for c in CITATION.findall(text)))
    return [c for c in cited if c in retrieved], [c for c in cited if c not in retrieved]


def _bare(tag: str) -> str:
    """'[source: notes.md#2]' or 'source: notes.md#2' -> 'notes.md#2'."""
    return re.sub(r"^\[?\s*source:\s*|\]$", "", tag.strip()).strip()


def _extract_json(text: str) -> str:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    return m.group(0) if m else text


def generate_structured(llm: ChatLLM, system: str, user: str, schema: type, retries: int = 1):
    """Ask for JSON, validate it with Pydantic, and on failure send the errors back once for repair."""
    raw = llm.chat(system, user)
    for attempt in range(retries + 1):
        try:
            return schema.model_validate(json.loads(_extract_json(raw))), raw
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt == retries:
                raise ValueError(f"model output failed validation: {e}") from e
            raw = llm.chat(system, f"{user}\n\nYour previous reply was invalid:\n{e}\n\nReturn corrected JSON only.")
    raise AssertionError("unreachable")


def _retrieve(question: str, retriever: HybridRetriever, llm: ChatLLM, source, rewrite: bool, trace: Trace):
    queries = [question]
    if rewrite:
        with trace.span("rewrite") as sp:
            queries = rewrite_queries(question, llm)
            sp["n_queries"] = len(queries)
    with trace.span("retrieve", method=retriever.method) as sp:
        result: RetrievalResult = (
            retrieve_multi(retriever, queries, source) if len(queries) > 1 else retriever.retrieve(question, source)
        )
        sp["n_chunks"], sp["sufficient"] = len(result.chunks), result.sufficient
    return result, queries


def ask(
    question: str,
    mode: Mode,
    retriever: HybridRetriever,
    llm: ChatLLM,
    source: str | None = None,
    rewrite: bool | None = None,
    trace_path: str | None = "default",
) -> Answer:
    rewrite = settings.query_rewrite if rewrite is None else rewrite
    trace_path = settings.trace_path if trace_path == "default" else trace_path
    trace = Trace("ask", attrs={"mode": mode, "rewrite": rewrite})
    try:
        return _ask(question, mode, retriever, llm, source, rewrite, trace)
    finally:
        trace.export(trace_path)


def _ask(question, mode, retriever, llm, source, rewrite, trace: Trace) -> Answer:
    with trace.span("safety"):
        allowed, msg = safety_filter(question)
    if not allowed:
        trace.attrs["outcome"] = "blocked"
        return Answer(text=msg, mode=mode, blocked=msg, grounded=False, trace_id=trace.trace_id)

    result, queries = _retrieve(question, retriever, llm, source, rewrite, trace)
    retrieved = [c.citation for c in result.chunks]
    if not result.sufficient and mode != "study_plan":
        trace.attrs["outcome"] = "insufficient_context"
        return Answer(
            INSUFFICIENT,
            mode,
            retrieved=retrieved,
            grounded=False,
            latency_ms=trace.latency(),
            queries=queries,
            trace_id=trace.trace_id,
        )

    bundle = get_prompt(mode)
    user = bundle.user_template.format(question=question, context=format_context(result.chunks))
    structured = None
    with trace.span("generate", structured=bundle.schema is not None):
        if bundle.schema is not None:
            obj, text = generate_structured(llm, bundle.system, user, bundle.schema)
            structured = obj.model_dump()
        else:
            text = llm.chat(bundle.system, user)

    with trace.span("verify_citations") as sp:
        if structured:
            items = structured.get("questions", structured.get("cards", []))
            cite_text = " ".join(f"[source: {_bare(t)}]" for item in items for t in item.get("citations", []))
        else:
            cite_text = text
        valid, invalid = check_citations(cite_text, retrieved)
        sp["valid"], sp["invalid"] = len(valid), len(invalid)
    trace.attrs["outcome"] = "answered"
    return Answer(
        text=text,
        mode=mode,
        citations=valid,
        invalid_citations=invalid,
        retrieved=retrieved,
        structured=structured,
        grounded=not invalid,
        latency_ms=trace.latency(),
        queries=queries,
        trace_id=trace.trace_id,
    )


def stream_answer(question: str, mode: Mode, retriever: HybridRetriever, llm: ChatLLM, source: str | None = None):
    """Yield ("token", text) events while the answer is generated, then one ("final", Answer) event.

    Only free-text modes stream; quiz and flashcards must be validated as a whole.
    """
    if mode in ("quiz", "flashcards"):
        raise ValueError("structured modes cannot be streamed")
    trace = Trace("stream", attrs={"mode": mode})
    allowed, msg = safety_filter(question)
    if not allowed:
        yield "final", Answer(text=msg, mode=mode, blocked=msg, grounded=False, trace_id=trace.trace_id)
        return
    result, queries = _retrieve(question, retriever, llm, source, False, trace)
    retrieved = [c.citation for c in result.chunks]
    if not result.sufficient and mode != "study_plan":
        yield "token", INSUFFICIENT
        yield "final", Answer(INSUFFICIENT, mode, retrieved=retrieved, grounded=False, trace_id=trace.trace_id)
        return
    bundle = get_prompt(mode)
    user = bundle.user_template.format(question=question, context=format_context(result.chunks))
    parts: list[str] = []
    with trace.span("generate"):
        for tok in llm.stream(bundle.system, user):
            parts.append(tok)
            yield "token", tok
    text = "".join(parts)
    valid, invalid = check_citations(text, retrieved)
    trace.export(settings.trace_path)
    yield (
        "final",
        Answer(
            text,
            mode,
            valid,
            invalid,
            retrieved,
            grounded=not invalid,
            latency_ms=trace.latency(),
            queries=queries,
            trace_id=trace.trace_id,
        ),
    )
