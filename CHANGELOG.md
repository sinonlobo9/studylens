# Changelog

All notable changes to StudyLens are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-21

First public release. Rebuilt from EduVox, a Generative AI course team project by Sumer Thakur, Sinon Robinson Lobo and Nithin Yash Menezes.

### Added

- Hybrid BM25 + dense retrieval fused with reciprocal rank fusion; optional cross-encoder reranking
- Idempotent ingestion with content-hashed chunk ids
- Insufficient-context guard, citation verification and Pydantic-validated quizzes and flashcards
- LLM-as-judge faithfulness evaluation, multi-query rewriting, request tracing and streaming
- FastAPI service, Streamlit app, Docker image, 47 tests and a retrieval quality gate in CI
