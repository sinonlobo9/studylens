"""LLM backends behind one interface: OpenAI, any OpenAI-compatible local server (Ollama), or none."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from ..config import settings


class ChatLLM(Protocol):
    def chat(self, system: str, user: str) -> str: ...

    def stream(self, system: str, user: str) -> Iterator[str]: ...


class OpenAICompatibleLLM:
    def __init__(self, model: str, api_key: str | None, base_url: str | None = None, temperature: float = 0.2):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self.model, self.temperature = model, temperature

    def chat(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""

    def stream(self, system: str, user: str) -> Iterator[str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            stream=True,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class RetrievalOnlyLLM:
    """Used when STUDYLENS_LLM_PROVIDER=none: returns the retrieved context so the app still works offline."""

    def chat(self, system: str, user: str) -> str:
        context = user.split("CONTEXT:", 1)[-1].strip()
        return "LLM disabled (retrieval-only mode). Most relevant passages:\n\n" + context

    def stream(self, system: str, user: str) -> Iterator[str]:
        yield self.chat(system, user)


def get_llm() -> ChatLLM:
    p = settings.llm_provider
    if p == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Set it in .env or use STUDYLENS_LLM_PROVIDER=none or ollama."
            )
        return OpenAICompatibleLLM(settings.chat_model, settings.openai_api_key)
    if p == "ollama":
        return OpenAICompatibleLLM(settings.chat_model, None, base_url=settings.ollama_base_url)
    if p == "none":
        return RetrievalOnlyLLM()
    raise ValueError(f"Unknown LLM provider: {p}")
