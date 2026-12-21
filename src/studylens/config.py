from __future__ import annotations

import os

from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "y")


class Settings(BaseModel):
    # LLM: "openai" | "ollama" | "none" (retrieval-only mode, no API key needed)
    llm_provider: str = os.getenv("STUDYLENS_LLM_PROVIDER", "openai").lower()
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    chat_model: str = os.getenv("STUDYLENS_CHAT_MODEL", "gpt-4o-mini")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

    # Storage
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "data/chroma")
    kb_dir: str = os.getenv("KB_DIR", "data/kb")

    # Embeddings: a sentence-transformers model name, or "hashing" (offline, for tests/CI)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    reranker_model: str | None = os.getenv("RERANKER_MODEL") or None  # e.g. cross-encoder/ms-marco-MiniLM-L-6-v2

    # Retrieval
    retrieval: str = os.getenv("RETRIEVAL", "hybrid")  # "dense" | "bm25" | "hybrid"
    top_k: int = int(os.getenv("TOP_K", "5"))
    min_dense_score: float = float(os.getenv("MIN_DENSE_SCORE", "0.25"))
    min_term_coverage: float = float(os.getenv("MIN_TERM_COVERAGE", "0.5"))
    query_rewrite: bool = _flag("QUERY_REWRITE", "false")
    trace_path: str | None = os.getenv("TRACE_PATH", "data/traces.jsonl") or None
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Audio (optional)
    use_local_whisper: bool = _flag("USE_LOCAL_WHISPER", "false")
    elevenlabs_api_key: str | None = os.getenv("ELEVENLABS_API_KEY") or None
    elevenlabs_voice_id: str | None = os.getenv("ELEVENLABS_VOICE_ID") or None


settings = Settings()
