"""REST API.

uvicorn studylens.api:app --reload
curl -F "files=@notes.pdf" localhost:8000/ingest
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question": "What is RuBisCO?", "mode": "tutor"}'
"""

from __future__ import annotations

import json
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import __version__
from .config import settings
from .llm.router import get_llm
from .pipeline import ask, stream_answer
from .prompts import MODES
from .rag.retrieve import HybridRetriever, load_reranker
from .rag.store import SUPPORTED_EXTS, get_vectorstore, ingest_files

app = FastAPI(title="StudyLens API", version=__version__)


@lru_cache(maxsize=1)
def retriever() -> HybridRetriever:
    return HybridRetriever(get_vectorstore(), reranker=load_reranker(settings.reranker_model))


class AskRequest(BaseModel):
    question: str
    mode: str = "tutor"
    source: str | None = None
    rewrite: bool | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": __version__,
        "llm_provider": settings.llm_provider,
        "retrieval": settings.retrieval,
    }


@app.post("/ingest")
def ingest(files: list[UploadFile]) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            name = Path(f.filename or "upload").name
            if Path(name).suffix.lower() not in SUPPORTED_EXTS:
                raise HTTPException(400, f"unsupported file type: {name}")
            dst = Path(tmp) / name
            with dst.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(str(dst))
        r = retriever()
        n = ingest_files(paths, r.vs)
        r.refresh()
    return {"files": len(paths), "chunks": n}


@app.post("/ask")
def ask_endpoint(req: AskRequest) -> dict:
    if req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    try:
        ans = ask(req.question, req.mode, retriever(), get_llm(), source=req.source, rewrite=req.rewrite)
    except ValueError as e:  # structured output failed validation twice
        raise HTTPException(502, str(e)) from e
    return ans.__dict__


@app.post("/ask/stream")
def ask_stream(req: AskRequest) -> StreamingResponse:
    """Server-sent events: `token` events while generating, then one `final` event with citations."""
    if req.mode not in ("tutor", "eli5", "study_plan"):
        raise HTTPException(400, "only tutor, eli5 and study_plan can be streamed")

    def events():
        for kind, payload in stream_answer(req.question, req.mode, retriever(), get_llm(), source=req.source):
            data = payload if kind == "token" else payload.__dict__
            yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
