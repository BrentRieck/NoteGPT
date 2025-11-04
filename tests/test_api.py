from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_llm_client
from app.openai_client import OpenAIClientError


class StubLLMClient:
    def __init__(self) -> None:
        self.summarize_calls: list[dict[str, object]] = []
        self.triage_calls: list[dict[str, object]] = []

    async def summarize(self, text: str, *, stream: bool = False):
        self.summarize_calls.append({"text": text, "stream": stream})
        if stream:
            return _stream_from_parts(["Summary ", "stream"])
        if text == "error":
            raise OpenAIClientError("failure")
        return "Summary text"

    async def triage(self, text: str, *, stream: bool = False):
        self.triage_calls.append({"text": text, "stream": stream})
        if stream:
            return _stream_from_parts(["Question?", "Next?"])
        if text == "error":
            raise OpenAIClientError("failure")
        return ["Question one?", "Question two?"]


def _stream_from_parts(parts: list[str]) -> AsyncIterator[str]:
    async def generator() -> AsyncIterator[str]:
        for piece in parts:
            await asyncio.sleep(0)
            yield piece
    return generator()


@pytest.fixture()
def test_client() -> TestClient:
    stub = StubLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: stub
    with TestClient(app) as client:
        client.stub = stub  # type: ignore[attr-defined]
        yield client
    app.dependency_overrides.clear()


def test_summarize_returns_summary(test_client: TestClient) -> None:
    response = test_client.post("/api/summarize", json={"text": "Patient note"})
    assert response.status_code == 200
    assert response.json() == {"summary": "Summary text"}
    assert test_client.stub.summarize_calls == [{"text": "Patient note", "stream": False}]  # type: ignore[attr-defined]


def test_summarize_streaming(test_client: TestClient) -> None:
    with test_client.stream("POST", "/api/summarize", json={"text": "Patient note", "stream": True}) as stream:
        chunks = [chunk.decode() for chunk in stream.iter_content()]
    joined = "".join(chunks)
    assert "Summary stream" in joined


def test_triage_returns_questions(test_client: TestClient) -> None:
    response = test_client.post("/api/triage", json={"text": "Patient note"})
    assert response.status_code == 200
    assert response.json() == {"questions": ["Question one?", "Question two?"]}
    assert test_client.stub.triage_calls == [{"text": "Patient note", "stream": False}]  # type: ignore[attr-defined]


def test_triage_streaming(test_client: TestClient) -> None:
    with test_client.stream("POST", "/api/triage", json={"text": "Patient note", "stream": True}) as stream:
        body = "".join(chunk.decode() for chunk in stream.iter_content())
    assert "Question?" in body and "Next?" in body


def test_error_from_client_returns_502(test_client: TestClient) -> None:
    response = test_client.post("/api/summarize", json={"text": "error"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Unable to contact language model"

    response = test_client.post("/api/triage", json={"text": "error"})
    assert response.status_code == 502
    assert response.json()["detail"] == "Unable to contact language model"
