"""LLM-as-judge faithfulness: does each cited source actually support the sentence that cites it?

Citation verification (pipeline.check_citations) only proves a cited chunk was retrieved.
This goes one step further: the answer is split into sentences, and a judge model checks
every (sentence, cited chunk) pair. Uncited sentences are reported separately.

    score = supported cited sentences / cited sentences
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..pipeline import CITATION, _bare

JUDGE_SYSTEM = "You are a strict fact-checker. You only judge whether the EVIDENCE supports the CLAIM."
JUDGE_PROMPT = """EVIDENCE:
{evidence}

CLAIM:
{claim}

Is every factual statement in the CLAIM directly supported by the EVIDENCE?
Reply with JSON only: {{"supported": true or false, "reason": "<one short sentence>"}}"""

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


@dataclass
class ClaimVerdict:
    claim: str
    sources: list[str]
    supported: bool
    reason: str = ""


@dataclass
class FaithfulnessReport:
    verdicts: list[ClaimVerdict] = field(default_factory=list)
    uncited: list[str] = field(default_factory=list)

    @property
    def score(self) -> float | None:
        return sum(v.supported for v in self.verdicts) / len(self.verdicts) if self.verdicts else None

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "n_cited": len(self.verdicts),
            "n_uncited": len(self.uncited),
            "unsupported": [v.__dict__ for v in self.verdicts if not v.supported],
            "uncited": self.uncited,
        }


def split_claims(answer: str) -> list[str]:
    lines = [ln.strip(" -*\t") for ln in answer.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    return [s.strip() for ln in lines for s in _SENT.split(ln) if len(s.strip()) > 15]


def judge_answer(answer: str, chunks_by_citation: dict[str, str], judge) -> FaithfulnessReport:
    report = FaithfulnessReport()
    for claim in split_claims(answer):
        cites = [_bare(c) for c in CITATION.findall(claim)]
        if not cites:
            report.uncited.append(claim)
            continue
        evidence = "\n\n".join(chunks_by_citation.get(c, "") for c in cites).strip()
        if not evidence:
            report.verdicts.append(ClaimVerdict(claim, cites, False, "cited source was not retrieved"))
            continue
        raw = judge.chat(JUDGE_SYSTEM, JUDGE_PROMPT.format(evidence=evidence, claim=CITATION.sub("", claim).strip()))
        try:
            m = re.search(r"\{.*\}", raw, re.S)
            obj = json.loads(m.group(0) if m else raw)
            report.verdicts.append(ClaimVerdict(claim, cites, bool(obj.get("supported")), str(obj.get("reason", ""))))
        except (json.JSONDecodeError, AttributeError):
            report.verdicts.append(ClaimVerdict(claim, cites, False, "judge returned invalid output"))
    return report


def run_answer_eval(questions_path: str, retriever, llm, judge, mode: str = "tutor") -> dict:
    """End-to-end: answer every benchmark question, then judge each cited sentence."""
    from pathlib import Path

    from ..pipeline import ask

    rows = [json.loads(line) for line in Path(questions_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    per_q, scores = [], []
    for row in rows:
        ans = ask(row["question"], mode, retriever, llm, trace_path=None)
        chunks = {c.citation: c.doc.page_content for c in retriever.retrieve(row["question"]).chunks}
        rep = judge_answer(ans.text, chunks, judge)
        if rep.score is not None:
            scores.append(rep.score)
        per_q.append({"question": row["question"], "grounded": ans.grounded, **rep.to_dict()})
    return {
        "mean_faithfulness": round(sum(scores) / len(scores), 3) if scores else None,
        "answers_with_invalid_citations": sum(not q["grounded"] for q in per_q),
        "uncited_sentences": sum(q["n_uncited"] for q in per_q),
        "questions": per_q,
    }


def main() -> None:
    import argparse
    from pathlib import Path

    from ..llm.router import get_llm
    from ..rag.retrieve import HybridRetriever
    from ..rag.store import get_vectorstore, ingest_files

    ap = argparse.ArgumentParser(prog="studylens.eval.faithfulness")
    ap.add_argument("--kb", default="data/kb")
    ap.add_argument("--questions", default="evals/retrieval_questions.jsonl")
    ap.add_argument("--out", default="evals/faithfulness_results.json")
    args = ap.parse_args()
    vs = get_vectorstore("faithfulness_eval", persist_dir="data/chroma_eval")
    ingest_files(sorted(str(p) for p in Path(args.kb).glob("*.md")), vs)
    llm = get_llm()
    res = run_answer_eval(args.questions, HybridRetriever(vs), llm, judge=llm)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print({k: v for k, v in res.items() if k != "questions"})


if __name__ == "__main__":
    main()
