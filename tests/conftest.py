import os

os.environ.setdefault("EMBEDDING_MODEL", "hashing")  # offline embeddings for every test
os.environ.setdefault("STUDYLENS_LLM_PROVIDER", "none")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from studylens.rag.retrieve import HybridRetriever  # noqa: E402
from studylens.rag.store import get_vectorstore, ingest_files, make_splitter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KB = sorted(str(p) for p in (ROOT / "data" / "kb").glob("*.md"))


class FakeLLM:
    """Returns scripted replies in order and records the prompts it received."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def stream(self, system: str, user: str):
        for word in self.chat(system, user).split(" "):
            yield word + " "


@pytest.fixture
def vs(tmp_path):
    store = get_vectorstore(f"t{tmp_path.name[-6:]}", persist_dir=str(tmp_path / "chroma"), embedding_model="hashing")
    ingest_files(KB, store, splitter=make_splitter(300, 50))
    return store


@pytest.fixture
def retriever(vs):
    return HybridRetriever(vs, method="hybrid", top_k=3, min_dense_score=0.99)  # rely on BM25 for "sufficient"
