import json

import pytest

from studylens.eval.faithfulness import judge_answer, run_answer_eval, split_claims
from studylens.pipeline import ask, stream_answer
from studylens.rag.query import rewrite_queries
from studylens.rag.retrieve import retrieve_multi
from studylens.tracing import Trace

from .conftest import ROOT, FakeLLM


def test_trace_records_spans_and_errors(tmp_path):
    t = Trace("x")
    with t.span("a", k=1):
        pass
    with pytest.raises(ZeroDivisionError), t.span("b"):
        _ = 1 / 0
    assert [s["status"] for s in t.spans] == ["ok", "error"] and t.spans[0]["k"] == 1
    t.export(tmp_path / "t.jsonl")
    assert json.loads((tmp_path / "t.jsonl").read_text())["trace_id"] == t.trace_id


def test_ask_writes_one_trace_per_request(retriever, tmp_path):
    path = tmp_path / "traces.jsonl"
    ans = ask("What does RuBisCO do?", "tutor", retriever, FakeLLM("ok"), trace_path=str(path))
    rec = json.loads(path.read_text())
    assert rec["trace_id"] == ans.trace_id and rec["attrs"]["outcome"] == "answered"
    assert [s["name"] for s in rec["spans"]] == ["safety", "retrieve", "generate", "verify_citations"]


def test_rewrite_queries_dedupes_and_falls_back():
    llm = FakeLLM('["Calvin cycle location", "what does rubisco do?", "stroma reactions"]')
    assert rewrite_queries("What does RuBisCO do?", llm) == [
        "What does RuBisCO do?",
        "Calvin cycle location",
        "stroma reactions",
    ]
    assert rewrite_queries("q?", FakeLLM("garbage")) == ["q?"]


def test_multi_query_finds_paraphrased_content(vs):
    from studylens.rag.retrieve import HybridRetriever

    retriever = HybridRetriever(vs, method="bm25", top_k=3)
    single = retriever.retrieve("that pigment thing inside plants")
    multi = retrieve_multi(retriever, ["that pigment thing inside plants", "chlorophyll absorbs light"])
    hit = lambda r: any("Chlorophyll absorbs" in c.doc.page_content for c in r.chunks)  # noqa: E731
    assert hit(multi) and multi.sufficient
    assert not single.sufficient  # without rewriting, the vague question finds nothing it trusts


def test_ask_with_rewrite_records_queries(retriever):
    llm = FakeLLM('["chlorophyll absorbs light"]', "Chlorophyll reflects green light.")
    ans = ask("that pigment thing inside plants", "tutor", retriever, llm, rewrite=True, trace_path=None)
    assert ans.queries == ["that pigment thing inside plants", "chlorophyll absorbs light"] and ans.grounded


def test_split_claims_skips_headings_and_short_bits():
    claims = split_claims("# Title\nA long enough first claim [source: a#1]. Second claim is here too.\n- ok")
    assert claims == ["A long enough first claim [source: a#1].", "Second claim is here too."]


def test_judge_answer_scores_supported_unsupported_and_uncited():
    answer = (
        "RuBisCO fixes carbon dioxide in the Calvin cycle [source: bio.md#1]. "
        "RuBisCO is found in the nucleus of animal cells [source: bio.md#1]. "
        "This sentence has no citation at all. "
        "Mitochondria make ATP [source: missing.md#9]."
    )
    judge = FakeLLM('{"supported": true, "reason": "stated"}', '{"supported": false, "reason": "not stated"}')
    rep = judge_answer(answer, {"bio.md#1": "RuBisCO fixes carbon dioxide onto RuBP in the stroma."}, judge)
    assert rep.score == pytest.approx(1 / 3) and len(rep.uncited) == 1
    assert rep.verdicts[2].reason == "cited source was not retrieved" and len(judge.calls) == 2


def test_answer_eval_end_to_end(retriever, tmp_path):
    q = tmp_path / "q.jsonl"
    q.write_text(json.dumps({"question": "What does RuBisCO do?"}) + "\n")
    cite = retriever.retrieve("What does RuBisCO do?").chunks[0].citation
    llm = FakeLLM(f"RuBisCO fixes carbon dioxide onto RuBP [source: {cite}].")
    res = run_answer_eval(str(q), retriever, llm, judge=FakeLLM('{"supported": true, "reason": "ok"}'))
    assert res["mean_faithfulness"] == 1.0 and res["answers_with_invalid_citations"] == 0


def test_streaming_yields_tokens_then_final(retriever):
    cite = retriever.retrieve("What does RuBisCO do?").chunks[0].citation
    events = list(
        stream_answer("What does RuBisCO do?", "tutor", retriever, FakeLLM(f"It fixes CO2 [source: {cite}]."))
    )
    kinds = [k for k, _ in events]
    assert kinds[-1] == "final" and kinds.count("token") >= 3
    assert events[-1][1].citations == [cite]
    with pytest.raises(ValueError):
        next(stream_answer("x y z", "quiz", retriever, FakeLLM("x")))


def test_api_stream(retriever, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import studylens.api as api

    monkeypatch.setattr(api, "retriever", lambda: retriever)
    monkeypatch.setattr(api, "get_llm", lambda: FakeLLM("Chlorophyll reflects green light."))
    with TestClient(api.app).stream("POST", "/ask/stream", json={"question": "Why are leaves green?"}) as r:
        body = "".join(r.iter_text())
    assert "event: token" in body and body.rstrip().splitlines()[-2] == "event: final"


def test_quality_gate_script_passes():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "scripts/check_retrieval.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_trace_export_failure_never_breaks_a_request(retriever, tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")  # a file where a directory is expected -> writing fails
    assert Trace("t").export(blocker / "traces.jsonl") is False
    ans = ask("What does RuBisCO do?", "tutor", retriever, FakeLLM("ok"), trace_path=str(blocker / "t.jsonl"))
    assert ans.text == "ok"
