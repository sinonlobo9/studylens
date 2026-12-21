# StudyLens

### A study assistant that only answers from your notes

**Upload lecture notes, then ask questions, get simplified explanations, quizzes, flashcards or a study plan, each grounded in your documents with verified citations. Hybrid search, validated structured outputs, a retrieval benchmark, a REST API and Docker.**

[![CI](https://github.com/sinonlobo9/studylens/actions/workflows/ci.yml/badge.svg)](https://github.com/sinonlobo9/studylens/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

StudyLens grew out of **EduVox**, a team project for a Generative AI course by Sumer Thakur, Sinon Robinson Lobo and Nithin Yash Menezes ([project report](docs/project_report.pdf)). StudyLens rebuilds the retrieval and generation core for reliability. A walkthrough video is attached to the repository's [Releases](../../releases).

```mermaid
flowchart LR
    U[Student question] --> S{Safety filter}
    S --> R[Hybrid retriever]
    R --> D[(Chroma<br/>dense vectors)]
    R --> B[BM25<br/>keyword index]
    D & B --> F[Reciprocal Rank Fusion<br/>+ optional cross-encoder rerank]
    F --> G{Enough relevant context?}
    G -->|no| N[Say so; no LLM call]
    G -->|yes| P[Mode prompt:<br/>tutor / ELI5 / quiz / flashcards / plan]
    P --> L[LLM: OpenAI, Ollama or none]
    L --> V[Validate JSON schema<br/>+ verify every citation]
    V --> A[Answer with sources]
```

## What changed from EduVox

| EduVox (course version) | StudyLens |
|---|---|
| README claimed hybrid retrieval, but only dense search was implemented | **Dense + BM25 fused with Reciprocal Rank Fusion**, optional cross-encoder reranking |
| Re-uploading a file added duplicate chunks every time | **Idempotent ingestion**: content-hashed chunk ids; changed files replace their old chunks |
| Answered even when nothing relevant was retrieved | **Insufficient-context guard**: if neither the vectors nor the keywords match, StudyLens says so and skips the LLM |
| Quiz JSON parsed best-effort, falling back to raw text | **Pydantic schemas** (4 distinct options, answer must be one of them); invalid output is sent back to the model once for repair |
| Citations were trusted as written | **Citation verification**: every `[source: file#chunk]` is checked against what was actually retrieved; invented ones are flagged |
| No protection against instructions hidden in documents | Prompts treat context as data and ignore embedded instructions |
| OpenAI only | OpenAI, **any OpenAI-compatible local model (Ollama)**, or retrieval-only mode with no key |
| Streamlit only | Streamlit UI with an **interactive quiz**, plus a **FastAPI** service and **Dockerfile** |
| One smoke test that downloaded a model | **47 offline tests** (hashing embeddings for CI), lint, and a **retrieval quality gate** that fails CI if hit@3 drops below 0.75 |
| No retrieval measurement | **Labelled benchmark**: 24 questions, hit@3 and MRR per method |
| No way to check answers were faithful | **LLM-as-judge faithfulness eval**: every cited sentence is checked against the chunk it cites |
| Vague questions retrieved poorly | **Multi-query rewriting**: the LLM proposes textbook phrasings, results are fused with RRF |
| No visibility into latency | **Request tracing**: each request gets a trace id and timed spans (safety, rewrite, retrieve, generate, verify) in `data/traces.jsonl` |
| Answers appeared all at once | **Streaming** over server-sent events (`POST /ask/stream`) |

## Retrieval benchmark

`evals/retrieval_questions.jsonl` holds 24 questions over the sample notes in `data/kb/` (33 chunks of about 300 characters). Half use the notes' exact terms ("What does RuBisCO do?"), half are paraphrases ("Why does plant growth slow down when it gets too hot?"). Relevance is labelled by an answer-bearing snippet, so labels survive changes to chunk size.

| Method | hit@3 | MRR | hit@3, exact terms | hit@3, paraphrases |
|---|---|---|---|---|
| BM25 | 0.79 | 0.68 | 0.92 | 0.67 |
| Dense (all-MiniLM-L6-v2) | 0.96 | 0.92 | 1.00 | 0.92 |
| Hybrid (RRF) | 0.96 | 0.91 | 1.00 | 0.92 |

BM25 finds exact terms reliably but misses a third of the paraphrased questions (67%). Dense retrieval closes most of that gap (92% on paraphrases, 96% overall). Hybrid fusion matches dense here (96%, MRR 0.91 vs 0.92) rather than beating it: on a 33-chunk corpus dense retrieval is already near the ceiling. Hybrid is kept as the default because exact-term matching matters more in large, jargon-heavy course material (formula names, course codes), which this benchmark does not yet cover. With 24 questions, one question is about 4 points, so small differences are noise.

## Evaluating answer quality, not just retrieval

Retrieval metrics say whether the right chunk was found; they say nothing about whether the answer is true to it. `make eval-faithfulness` answers every benchmark question, splits each answer into sentences, and asks a judge model whether each sentence is supported by the chunk it cites. It reports the share of supported sentences, sentences that cite chunks never retrieved, and sentences with no citation at all. Judge models make mistakes too, so spot-check a sample of its verdicts by hand before trusting the number.

## Quickstart

```bash
git clone https://github.com/sinonlobo9/studylens.git studylens
cd studylens
pip install -e ".[embeddings,app,api,dev]"
cp .env.example .env            # add OPENAI_API_KEY, or set STUDYLENS_LLM_PROVIDER=ollama / none

pytest -q                       # 47 tests, offline, ~5 s
make ingest                     # index the sample notes
make app                        # Streamlit UI on :8501
make api                        # REST API on :8000 (docs at /docs)
make eval-retrieval             # BM25 vs dense vs hybrid
make eval-faithfulness          # LLM-as-judge faithfulness (needs an LLM)
make docker                     # containerised UI
```

```bash
curl -F "files=@lecture3.pdf" localhost:8000/ingest
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question": "Where does the Calvin cycle happen?", "mode": "quiz"}'
curl -N -X POST localhost:8000/ask/stream -H 'content-type: application/json' \
     -d '{"question": "Why are leaves green?", "mode": "eli5"}'
```

## Learning modes

The mode changes the prompt template, not the model.

| Mode | Output |
|---|---|
| Tutor | direct answer, key points, example, inline citations |
| ELI5 | plain-language explanation, analogy, 3-bullet recap |
| Quiz | validated multiple-choice JSON, rendered as an interactive quiz with scoring |
| Flashcards | validated front/back cards |
| Study plan | 7-day plan built from the topics in your documents |

Optional voice: speech-to-text with the OpenAI Whisper API or local `faster-whisper`, and text-to-speech with ElevenLabs.

## Project structure

```
src/studylens/
  pipeline.py          safety -> [rewrite] -> retrieve -> prompt -> generate -> validate -> verify citations; streaming
  tracing.py           per-request trace id and timed spans
  rag/query.py         multi-query rewriting
  rag/store.py         Chroma store, chunking, idempotent ingestion
  rag/retrieve.py      dense + BM25 + RRF + rerank, insufficient-context check
  rag/embeddings.py    sentence-transformers or offline hashing embeddings
  prompts.py           mode templates
  schemas.py           Quiz / Flashcard schemas
  llm/router.py        OpenAI, Ollama, retrieval-only
  safety.py            blocks card numbers, SSNs, emails, passwords, oversized input
  api.py               FastAPI service
  eval/retrieval_eval.py   retrieval benchmark
  eval/faithfulness.py     LLM-as-judge faithfulness
  audio/               STT / TTS (optional)
app/streamlit_app.py   UI
data/kb/               sample study notes used by the benchmark
evals/                 labelled questions and results
docs/                  original project report and write-up
```

## Limitations

- The benchmark covers three short documents; it shows how methods differ, not how they perform on a full course.
- The faithfulness judge is itself an LLM and can be wrong; its verdicts should be calibrated against a hand-labelled sample.
- The safety filter is pattern-based and will miss some personal data.

## License

MIT — see [LICENSE](LICENSE).
