"""Chroma vector store + ingestion with stable chunk ids.

v1 assigned ids implicitly, so re-uploading the same PDF added duplicate chunks every time.
Here each chunk id is a hash of (source, chunk number, text): re-ingesting is idempotent,
and changed files replace their old chunks.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import settings
from ..logging_utils import get_logger
from .embeddings import get_embeddings

logger = get_logger(__name__)
SUPPORTED_EXTS = {".pdf", ".txt", ".md"}


@lru_cache(maxsize=4)
def _embeddings(name: str):
    return get_embeddings(name)


def get_vectorstore(
    collection: str = "studylens", persist_dir: str | None = None, embedding_model: str | None = None
) -> Chroma:
    return Chroma(
        collection_name=collection,
        embedding_function=_embeddings(embedding_model or settings.embedding_model),
        persist_directory=persist_dir or settings.chroma_persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def make_splitter(chunk_size: int | None = None, overlap: int | None = None) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=overlap if overlap is not None else settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def load_file(path: str) -> list[Document]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        return PyPDFLoader(path).load()
    if ext in (".txt", ".md"):
        with open(path, encoding="utf-8") as f:
            return [Document(page_content=f.read(), metadata={})]
    raise ValueError(f"Unsupported file type: {ext}")


def chunk_documents(docs: list[Document], source: str, splitter=None) -> list[Document]:
    splitter = splitter or make_splitter()
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata = {"source": source, "chunk_id": i, "page": c.metadata.get("page", -1)}
    return chunks


def chunk_uid(c: Document) -> str:
    raw = f"{c.metadata['source']}|{c.metadata['chunk_id']}|{c.page_content}".encode()
    return hashlib.sha1(raw).hexdigest()


def ingest_files(paths: Iterable[str], vs: Chroma | None = None, splitter=None) -> int:
    vs = vs or get_vectorstore()
    total = 0
    for path in paths:
        source = os.path.basename(path)
        chunks = chunk_documents(load_file(path), source, splitter)
        existing = vs.get(where={"source": source}, include=[])["ids"]
        new_ids = [chunk_uid(c) for c in chunks]
        stale = sorted(set(existing) - set(new_ids))
        if stale:
            vs.delete(ids=stale)
        missing = [(c, i) for c, i in zip(chunks, new_ids) if i not in set(existing)]
        if missing:
            vs.add_documents([c for c, _ in missing], ids=[i for _, i in missing])
        total += len(chunks)
        logger.info("%s: %d chunks (%d new, %d removed)", source, len(chunks), len(missing), len(stale))
    return total


def all_chunks(vs: Chroma) -> list[Document]:
    data = vs.get(include=["documents", "metadatas"])
    return [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
