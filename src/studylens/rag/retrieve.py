"""Hybrid retrieval: dense vectors + BM25, fused with Reciprocal Rank Fusion, optional cross-encoder rerank.

Why hybrid: dense embeddings match paraphrases ("how do plants make food") while BM25
matches exact terms that embeddings blur (formula names, acronyms, course codes).
RRF combines the two rankings without needing their scores to be comparable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from ..config import settings
from .store import all_chunks

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "about",
        "into",
        "than",
        "then",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def term_coverage(query: str, text: str) -> float:
    """Share of the query's content words that appear in ``text``."""
    q = set(tokenize(query))
    return len(q & set(tokenize(text))) / len(q) if q else 0.0


def key(d: Document) -> str:
    return f"{d.metadata.get('source')}#{d.metadata.get('chunk_id')}"


@dataclass
class RetrievedChunk:
    doc: Document
    score: float
    dense_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None
    signals: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return key(self.doc)


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    sufficient: bool  # False when nothing relevant was found: the answer must say so


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(
        self,
        vs,
        method: str | None = None,
        top_k: int | None = None,
        min_dense_score: float | None = None,
        reranker=None,
    ) -> None:
        self.vs = vs
        self.method = method or settings.retrieval
        self.top_k = top_k or settings.top_k
        self.min_dense_score = settings.min_dense_score if min_dense_score is None else min_dense_score
        self.reranker = reranker
        self.min_term_coverage = settings.min_term_coverage
        self._bm25: BM25Okapi | None = None
        self._docs: list[Document] = []

    def refresh(self) -> None:
        """Rebuild the BM25 index from the vector store (call after ingesting)."""
        self._docs = all_chunks(self.vs)
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self._docs]) if self._docs else None

    def _dense(self, query: str, n: int) -> list[tuple[Document, float]]:
        # The collection uses cosine distance, so similarity = 1 - distance (range -1..1).
        return [(d, 1.0 - float(dist)) for d, dist in self.vs.similarity_search_with_score(query, k=n)]

    def _bm25_search(self, query: str, n: int) -> list[tuple[Document, float]]:
        if self._bm25 is None:
            self.refresh()
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [(self._docs[i], float(scores[i])) for i in order[:n] if scores[i] > 0]

    def retrieve(self, query: str, source: str | None = None) -> RetrievalResult:
        n = self.top_k * 3
        dense = self._dense(query, n) if self.method in ("dense", "hybrid") else []
        lexical = self._bm25_search(query, n) if self.method in ("bm25", "hybrid") else []
        if source:
            dense = [(d, s) for d, s in dense if d.metadata.get("source") == source]
            lexical = [(d, s) for d, s in lexical if d.metadata.get("source") == source]

        docs = {key(d): d for d, _ in dense} | {key(d): d for d, _ in lexical}
        dense_rank = {key(d): r for r, (d, _) in enumerate(dense, 1)}
        dense_score = {key(d): float(s) for d, s in dense}
        bm25_rank = {key(d): r for r, (d, _) in enumerate(lexical, 1)}
        fused = rrf([list(dense_rank), list(bm25_rank)])
        ranked = sorted(fused, key=lambda k_: -fused[k_])

        chunks = [
            RetrievedChunk(docs[k_], fused[k_], dense_score.get(k_), bm25_rank.get(k_), dense_rank.get(k_))
            for k_ in ranked
        ]
        if self.reranker is not None and chunks:
            scores = self.reranker.predict([(query, c.doc.page_content) for c in chunks])
            for c, s in zip(chunks, scores):
                c.signals["rerank"] = float(s)
            chunks.sort(key=lambda c: -c.signals["rerank"])
        chunks = chunks[: self.top_k]

        best_dense = max((c.dense_score or 0.0) for c in chunks) if chunks else 0.0
        coverage = max((term_coverage(query, c.doc.page_content) for c in chunks), default=0.0)
        sufficient = bool(chunks) and (best_dense >= self.min_dense_score or coverage >= self.min_term_coverage)
        return RetrievalResult(chunks, sufficient)


def retrieve_multi(retriever: HybridRetriever, queries: list[str], source: str | None = None) -> RetrievalResult:
    """Retrieve for several phrasings and fuse the per-query rankings with RRF."""
    results = [retriever.retrieve(q, source=source) for q in queries]
    by_key = {c.citation: c for r in results for c in r.chunks}
    fused = rrf([[c.citation for c in r.chunks] for r in results])
    ranked = sorted(fused, key=lambda k_: -fused[k_])[: retriever.top_k]
    chunks = []
    for k_ in ranked:
        c = by_key[k_]
        c.signals["multi_query_score"] = fused[k_]
        chunks.append(c)
    return RetrievalResult(chunks, any(r.sufficient for r in results))


def load_reranker(name: str | None):
    if not name:
        return None
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def format_context(chunks: list[RetrievedChunk], max_chars: int = 6000) -> str:
    parts, used = [], 0
    for c in chunks:
        block = f"[source: {c.citation}]\n{c.doc.page_content.strip()}\n\n"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "".join(parts).strip()
