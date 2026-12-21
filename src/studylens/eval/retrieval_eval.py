"""Retrieval evaluation: hit rate and MRR for dense vs. BM25 vs. hybrid on a labelled question set.

Relevance is labelled by an answer-bearing *snippet* rather than a chunk id, so the
labels stay valid when chunk size or overlap change.

    python -m studylens.eval.retrieval_eval --kb data/kb --questions evals/retrieval_questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def score_rankings(rankings: list[list[str]], snippets: list[str], k: int) -> dict:
    hits, rr = 0, 0.0
    for chunks, snip in zip(rankings, snippets):
        pos = next((i for i, c in enumerate(chunks[:k], 1) if _norm(snip) in _norm(c)), None)
        if pos:
            hits += 1
            rr += 1 / pos
    n = max(len(snippets), 1)
    return {f"hit@{k}": round(hits / n, 3), "mrr": round(rr / n, 3), "n": len(snippets)}


def run(
    kb: str,
    questions: str,
    methods=("bm25", "dense", "hybrid"),
    k: int = 3,
    embedding_model: str | None = None,
    chunk_size: int = 300,
) -> dict:
    from ..rag.retrieve import HybridRetriever
    from ..rag.store import get_vectorstore, ingest_files, make_splitter

    rows = [json.loads(line) for line in Path(questions).read_text().splitlines() if line.strip()]
    files = sorted(str(p) for p in Path(kb).iterdir() if p.suffix in {".md", ".txt", ".pdf"})
    out: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        vs = get_vectorstore("eval", persist_dir=tmp, embedding_model=embedding_model)
        n_chunks = ingest_files(files, vs, splitter=make_splitter(chunk_size, 50))
        out["_setup"] = {
            "chunks": n_chunks,
            "chunk_size": chunk_size,
            "k": k,
            "questions": len(rows),
            "embedding_model": embedding_model or "default",
        }
        for m in methods:
            r = HybridRetriever(vs, method=m, top_k=k, min_dense_score=0.0)
            rankings = [[c.doc.page_content for c in r.retrieve(row["question"]).chunks] for row in rows]
            out[m] = score_rankings(rankings, [row["snippet"] for row in rows], k)
            by_kind: dict = {}
            for kind in sorted({row.get("kind", "all") for row in rows}):
                idx = [i for i, row in enumerate(rows) if row.get("kind", "all") == kind]
                by_kind[kind] = score_rankings([rankings[i] for i in idx], [rows[i]["snippet"] for i in idx], k)
            out[m]["by_kind"] = by_kind
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="studylens.eval.retrieval_eval")
    ap.add_argument("--kb", default="data/kb")
    ap.add_argument("--questions", default="evals/retrieval_questions.jsonl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--chunk-size", type=int, default=300)
    ap.add_argument("--methods", nargs="+", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--embedding-model")
    ap.add_argument("--out", default="evals/retrieval_results.json")
    args = ap.parse_args(argv)
    res = run(args.kb, args.questions, args.methods, args.k, args.embedding_model, args.chunk_size)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(res["_setup"])
    for m, r in res.items():
        if m.startswith("_"):
            continue
        print(
            f"{m:7s} hit@{args.k}={r[f'hit@{args.k}']:.3f}  MRR={r['mrr']:.3f}  "
            + "  ".join(f"{k}: {v[f'hit@{args.k}']:.2f}" for k, v in r["by_kind"].items())
        )


if __name__ == "__main__":
    main()
