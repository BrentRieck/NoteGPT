"""OpenAI client wrapper for summarization and triage prompts."""
from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Optional, TypeVar, Union

import httpx
from openai import APIError, APITimeoutError, AsyncOpenAI, RateLimitError

from .prompts import SUMMARIZE_SYSTEM, TRIAGE_SYSTEM

LOGGER = logging.getLogger(__name__)


__all__ = ['OpenAIClient', 'OpenAIClientError', 'parse_questions']


class OpenAIClientError(RuntimeError):
    """Raised when an OpenAI request fails after retries."""


T = TypeVar("T")


def _strip_numbering(text: str) -> str:
    """Remove leading numbering or bullet characters from a line."""

    cleaned = re.sub(r"^\s*[\-\*\u2022]+\s*", "", text)
    cleaned = re.sub(r"^\s*\d+[\).\-\s]*", "", cleaned)
    return cleaned.strip()


def parse_questions(response_text: str) -> list[str]:
    """Normalize triage output into a list of question strings."""

    questions: list[str] = []
    buffer: list[str] = []
    for raw_line in response_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _strip_numbering(line)
        if not line:
            continue
        buffer.append(line)

    if buffer:
        questions.extend(buffer)
    elif response_text.strip():
        questions.append(response_text.strip())

    return questions


@dataclass
class OpenAIClient:
    """A thin asynchronous wrapper around the OpenAI Chat Completions API."""

    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 30.0
    max_retries: int = 3
    retry_initial_delay: float = 0.5
    http_client: Optional[httpx.AsyncClient] = None
    _client: Optional[AsyncOpenAI] = None

    def __post_init__(self) -> None:  # noqa: D401 - standard dataclass hook
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY")
        if self.model is None:
            self.model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise OpenAIClientError("OPENAI_API_KEY environment variable is required")
        client_kwargs: dict[str, Any] = {"api_key": self.api_key}
        if self.base_url or os.getenv("OPENAI_BASE_URL"):
            client_kwargs["base_url"] = self.base_url or os.getenv("OPENAI_BASE_URL")
        if self.http_client is not None:
            client_kwargs["http_client"] = self.http_client
        self._client = AsyncOpenAI(**client_kwargs)

    async def summarize(self, text: str, *, stream: bool = False) -> Union[str, AsyncIterator[str]]:
        """Summarize clinical notes."""

        if not text or not text.strip():
            raise ValueError("text must not be empty")
        messages = [
            {"role": "system", "content": SUMMARIZE_SYSTEM},
            {"role": "user", "content": text.strip()},
        ]
        return await self._chat(messages, stream=stream)

    async def triage(
        self, text: str, *, stream: bool = False
    ) -> Union[list[str], AsyncIterator[str]]:
        """Generate triage questions from clinical notes."""

        if not text or not text.strip():
            raise ValueError("text must not be empty")
        messages = [
            {"role": "system", "content": TRIAGE_SYSTEM},
            {"role": "user", "content": text.strip()},
        ]
        result = await self._chat(messages, stream=stream)
        if stream:
            return result  # type: ignore[return-value]
        return parse_questions(result)  # type: ignore[arg-type]

    async def _chat(
        self, messages: list[dict[str, str]], *, stream: bool
    ) -> Union[str, AsyncIterator[str]]:
        """Call the OpenAI Chat Completions API with retry logic."""

        if self._client is None:
            raise OpenAIClientError("OpenAI client is not initialized")

        if stream:
            stream_resp = await self._run_with_retries(
                partial(
                    self._client.chat.completions.create,
                    model=self.model,
                    messages=messages,
                    stream=True,
                )
            )
            return self._stream_chunks(stream_resp)

        completion = await self._run_with_retries(
            partial(
                self._client.chat.completions.create,
                model=self.model,
                messages=messages,
                stream=False,
            )
        )
        content = _extract_message_content(completion)
        if not content:
            raise OpenAIClientError("OpenAI response did not contain any text")
        return content

    async def _run_with_retries(self, func: Callable[[], Awaitable[T]]) -> T:
        delay = self.retry_initial_delay
        attempt = 0
        while True:
            try:
                return await func()
            except (APIError, RateLimitError, APITimeoutError, httpx.HTTPError, TimeoutError) as exc:
                attempt += 1
                if attempt > self.max_retries:
                    raise OpenAIClientError("OpenAI request failed after retries") from exc
                LOGGER.warning("OpenAI request failed (%s). Retrying in %.1fs", exc, delay)
                await asyncio.sleep(delay)
                delay *= 2

    def _stream_chunks(self, stream_resp: Any) -> AsyncIterator[str]:
        async def generator() -> AsyncIterator[str]:
            async for chunk in stream_resp:
                text = _extract_chunk_delta(chunk)
                if text:
                    yield text
        return generator()


def _extract_message_content(completion: Any) -> str:
    choices = getattr(completion, "choices", None)
    if choices is None and isinstance(completion, dict):
        choices = completion.get("choices", [])
    if not choices:
        return ""
    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message")
    if not message:
        return ""
    if isinstance(message, dict):
        return (message.get("content") or "").strip()
    content = getattr(message, "content", "")
    return (content or "").strip()


def _extract_chunk_delta(chunk: Any) -> str:
    choices = getattr(chunk, "choices", None)
    if choices is None and isinstance(chunk, dict):
        choices = chunk.get("choices", [])
    if not choices:
        return ""
    pieces: list[str] = []
    for choice in choices:
        delta = getattr(choice, "delta", None)
        if delta is None and isinstance(choice, dict):
            delta = choice.get("delta")
        if not delta:
            continue
        if isinstance(delta, dict):
            text = delta.get("content")
        else:
            text = getattr(delta, "content", None)
        if text:
            pieces.append(str(text))
    return "".join(pieces)
