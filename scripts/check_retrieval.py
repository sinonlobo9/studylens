"""CI quality gate: fail the build if offline BM25 retrieval quality regresses.

python scripts/check_retrieval.py --min-hit 0.75
"""

import argparse
import sys

from studylens.eval.retrieval_eval import run

ap = argparse.ArgumentParser()
ap.add_argument("--min-hit", type=float, default=0.75)
args = ap.parse_args()
res = run("data/kb", "evals/retrieval_questions.jsonl", methods=("bm25",), embedding_model="hashing")
hit = res["bm25"]["hit@3"]
print(f"BM25 hit@3 = {hit:.3f} (threshold {args.min_hit})")
sys.exit(0 if hit >= args.min_hit else 1)
