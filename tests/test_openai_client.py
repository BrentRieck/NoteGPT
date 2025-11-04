from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from openai import APIError

from app.openai_client import (
    OpenAIClient,
    OpenAIClientError,
    _extract_chunk_delta,
    _extract_message_content,
    parse_questions,
)


class DummyMessage(SimpleNamespace):
    pass


class DummyChoice(SimpleNamespace):
    pass


@pytest.mark.asyncio()
async def test_summarize_uses_system_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        message = DummyMessage(content="Summary result")
        choice = DummyChoice(message=message)
        return SimpleNamespace(choices=[choice])

    class DummyCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return await fake_create(**kwargs)

    class DummyChat(SimpleNamespace):
        completions: DummyCompletions

    class DummyClient(SimpleNamespace):
        chat: DummyChat

    dummy = DummyClient(chat=DummyChat(completions=DummyCompletions()))
    monkeypatch.setattr("app.openai_client.AsyncOpenAI", lambda **_: dummy)

    client = OpenAIClient(api_key="key", model="gpt-test")
    summary = await client.summarize("Patient note")
    assert summary == "Summary result"
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1]["content"] == "Patient note"


@pytest.mark.asyncio()
async def test_triage_parses_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_create(**kwargs: Any) -> Any:
        text = "1. First?\n- Second?\nThird?"
        choice = DummyChoice(message=DummyMessage(content=text))
        return SimpleNamespace(choices=[choice])

    class DummyCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return await fake_create(**kwargs)

    dummy = SimpleNamespace(chat=SimpleNamespace(completions=DummyCompletions()))
    monkeypatch.setattr("app.openai_client.AsyncOpenAI", lambda **_: dummy)

    client = OpenAIClient(api_key="key", model="gpt-test")
    questions = await client.triage("Patient note")
    assert questions == ["First?", "Second?", "Third?"]


@pytest.mark.asyncio()
async def test_streaming_yields_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyStream:
        def __aiter__(self):
            self._items = iter([
                SimpleNamespace(choices=[DummyChoice(delta=DummyMessage(content="Hello"))]),
                SimpleNamespace(choices=[DummyChoice(delta=DummyMessage(content=" world"))]),
            ])
            return self

        async def __anext__(self):
            try:
                return next(self._items)
            except StopIteration as exc:  # pragma: no cover - required by protocol
                raise StopAsyncIteration from exc

    async def fake_create(**kwargs: Any) -> Any:
        if kwargs.get("stream"):
            return DummyStream()
        choice = DummyChoice(message=DummyMessage(content="complete"))
        return SimpleNamespace(choices=[choice])

    class DummyCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return await fake_create(**kwargs)

    dummy = SimpleNamespace(chat=SimpleNamespace(completions=DummyCompletions()))
    monkeypatch.setattr("app.openai_client.AsyncOpenAI", lambda **_: dummy)

    client = OpenAIClient(api_key="key", model="gpt-test")
    stream = await client.summarize("Patient note", stream=True)
    chunks = []
    async for part in stream:
        chunks.append(part)
    assert "".join(chunks) == "Hello world"


@pytest.mark.asyncio()
async def test_retries_then_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = 0

    async def fake_create(**kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        raise APIError(message="boom", request=None, response=None)

    class DummyCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return await fake_create(**kwargs)

    dummy = SimpleNamespace(chat=SimpleNamespace(completions=DummyCompletions()))
    monkeypatch.setattr("app.openai_client.AsyncOpenAI", lambda **_: dummy)

    client = OpenAIClient(api_key="key", model="gpt-test", max_retries=1, retry_initial_delay=0)

    with pytest.raises(OpenAIClientError):
        await client.summarize("Patient note")
    assert attempts == 2


def test_parse_questions_handles_empty() -> None:
    assert parse_questions("") == []
    assert parse_questions("Only one question?") == ["Only one question?"]


def test_extract_helpers() -> None:
    completion = {"choices": [{"message": {"content": " Result "}}]}
    assert _extract_message_content(completion) == "Result"

    chunk = {"choices": [{"delta": {"content": "part"}}]}
    assert _extract_chunk_delta(chunk) == "part"
