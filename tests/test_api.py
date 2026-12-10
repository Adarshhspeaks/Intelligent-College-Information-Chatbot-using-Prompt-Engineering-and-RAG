"""Offline unit and API tests using MockLLM and FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

from backend.llm import MockLLM
from backend.main import app, _ip_request_timestamps
from backend.rag import _CACHED_LLM_INSTANCES, _RESPONSE_CACHE, answer
import retrieve


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    """Isolate cache, rate limiter, and MockLLM for each test."""
    _RESPONSE_CACHE.clear()
    _ip_request_timestamps.clear()
    _CACHED_LLM_INSTANCES["gemini"] = MockLLM()
    _CACHED_LLM_INSTANCES["mock"] = MockLLM()
    monkeypatch.setattr(retrieve, "retrieve", lambda q, k=8: [])
    yield
    _RESPONSE_CACHE.clear()
    _ip_request_timestamps.clear()


def test_health_and_versions():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    versions = client.get("/versions")
    assert versions.status_code == 200
    ids = {v["id"] for v in versions.json()}
    assert ids == {"v1", "v2", "v3", "v4"}


def test_chat_v3_and_cache():
    client = TestClient(app)
    r1 = client.post("/chat", json={"question": "What is B.Tech CSE fee?", "version": "v3"})
    assert r1.status_code == 200
    data1 = r1.json()
    assert data1["version"] == "v3"
    assert data1["answer"]

    # Second identical request should hit TTL cache
    r2 = client.post("/chat", json={"question": "what is b.tech cse fee?", "version": "v3"})
    assert r2.status_code == 200
    assert r2.json()["answer"] == data1["answer"]
    assert r2.json()["latency"] <= 0.05


def test_chat_v4_greeting_fast_path_and_trace():
    client = TestClient(app)
    r = client.post("/chat", json={"question": "hi", "version": "v4"})
    assert r.status_code == 200
    data = r.json()
    assert data["version"] == "v4"
    assert data["llm_calls"] == 0
    assert data["sources"] == []


def test_chat_multi_turn_bypasses_cache():
    res = answer(
        "What about hostel fees?",
        version="v3",
        provider="mock",
        history=[{"role": "user", "content": "What is B.Tech CSE fee?"}],
    )
    assert res["answer"]
    assert len(_RESPONSE_CACHE) == 0


def test_chat_validation():
    client = TestClient(app)
    assert client.post("/chat", json={"question": "   ", "version": "v3"}).status_code == 400
    assert client.post("/chat", json={"question": "a" * 301, "version": "v3"}).status_code == 422


def test_bm25_tokenizer():
    assert retrieve._tokenize("B.Tech CSE 124000") == ["b", "tech", "cse", "124000"]
