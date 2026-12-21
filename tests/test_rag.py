from pathlib import Path

from studylens.eval.retrieval_eval import run, score_rankings
from studylens.rag.retrieve import HybridRetriever
from studylens.rag.store import ingest_files, make_splitter

from .conftest import KB, ROOT


def test_reingest_is_idempotent(vs):
    before = len(vs.get(include=[])["ids"])
    ingest_files(KB, vs, splitter=make_splitter(300, 50))
    assert len(vs.get(include=[])["ids"]) == before


def test_changed_file_replaces_old_chunks(vs, tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("Mitochondria are the powerhouse of the cell. " * 30)
    ingest_files([str(f)], vs)
    f.write_text("Ribosomes build proteins.")
    ingest_files([str(f)], vs)
    texts = vs.get(where={"source": "notes.md"}, include=["documents"])["documents"]
    assert texts == ["Ribosomes build proteins."]


def test_bm25_finds_exact_terms(vs):
    r = HybridRetriever(vs, method="bm25", top_k=3)
    res = r.retrieve("What does RuBisCO do?")
    assert res.sufficient and any("RuBisCO fixes carbon dioxide" in c.doc.page_content for c in res.chunks[:2])


def test_hybrid_returns_fused_scores_and_citations(retriever):
    res = retriever.retrieve("What is the load factor of a hash table?")
    assert len(res.chunks) == 3
    assert all("#" in c.citation for c in res.chunks)
    assert res.chunks[0].score >= res.chunks[-1].score


def test_off_topic_questions_are_insufficient(retriever):
    for q in ("Who won the 1998 football world cup?", "What is the capital of France?", "How do I bake bread?"):
        assert retriever.retrieve(q).sufficient is False, q


def test_source_filter(retriever):
    res = retriever.retrieve("What is a stack?", source="data_structures.md")
    assert res.chunks and all(c.doc.metadata["source"] == "data_structures.md" for c in res.chunks)


def test_score_rankings():
    out = score_rankings([["xx ABC yy", "z"], ["q", "no"]], ["abc", "nothing"], k=2)
    assert out == {"hit@2": 0.5, "mrr": 0.5, "n": 2}


def test_benchmark_runs_offline():
    res = run(
        str(ROOT / "data" / "kb"),
        str(Path(ROOT, "evals", "retrieval_questions.jsonl")),
        methods=("bm25",),
        embedding_model="hashing",
    )
    assert res["_setup"]["questions"] == 24 and res["bm25"]["hit@3"] >= 0.75
