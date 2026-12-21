from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import studylens.api as api  # noqa: E402

from .conftest import FakeLLM  # noqa: E402


@pytest.fixture
def client(retriever, monkeypatch):
    monkeypatch.setattr(api, "retriever", lambda: retriever)
    monkeypatch.setattr(api, "get_llm", lambda: FakeLLM("Answer."))
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ask_and_mode_validation(client):
    r = client.post("/ask", json={"question": "What is a hash table collision?", "mode": "tutor"})
    assert r.status_code == 200 and r.json()["text"] == "Answer." and r.json()["retrieved"]
    assert client.post("/ask", json={"question": "x y z", "mode": "poem"}).status_code == 400


def test_ingest_endpoint(client):
    files = [("files", ("extra.md", b"Osmosis moves water across a membrane.", "text/markdown"))]
    assert client.post("/ingest", files=files).json() == {"files": 1, "chunks": 1}
    bad = [("files", ("x.exe", b"MZ", "application/octet-stream"))]
    assert client.post("/ingest", files=bad).status_code == 400


def test_streamlit_app_renders():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=60
    ).run()
    assert not at.exception and "StudyLens" in at.title[0].value
