"""FastAPI application exposing summarization and triage endpoints."""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Annotated, AsyncIterator

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, validator

from .openai_client import OpenAIClient, OpenAIClientError

LOGGER = logging.getLogger(__name__)

app = FastAPI(title="Triage Note", version="2.0.0")


class SummarizeRequest(BaseModel):
    text: str = Field(..., description="Raw clinical note to summarize")
    stream: bool = Field(False, description="Return a streaming response")

    @validator("text")
    def validate_text(cls, value: str) -> str:  # noqa: D417 - pydantic signature
        if not value or not value.strip():
            raise ValueError("text must not be empty")
        return value


class SummarizeResponse(BaseModel):
    summary: str


class TriageRequest(BaseModel):
    text: str = Field(..., description="Raw clinical note to analyze")
    stream: bool = Field(False, description="Return a streaming response")

    @validator("text")
    def validate_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("text must not be empty")
        return value


class TriageResponse(BaseModel):
    questions: list[str]


@lru_cache()
def get_llm_client() -> OpenAIClient:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable must be configured")
    return OpenAIClient(api_key=api_key, model=os.getenv("OPENAI_MODEL"), base_url=os.getenv("OPENAI_BASE_URL"))


LLMClientDep = Annotated[OpenAIClient, Depends(get_llm_client)]


def _model_to_dict(model: BaseModel) -> dict[str, object]:
    if hasattr(model, 'model_dump'):
        return model.model_dump()  # type: ignore[call-arg]
    return model.dict()


def _sse_response(stream: AsyncIterator[str]) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        async for chunk in stream:
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/summarize", response_model=SummarizeResponse)
async def summarize(payload: SummarizeRequest, client: LLMClientDep) -> JSONResponse | StreamingResponse:
    try:
        if payload.stream:
            stream = await client.summarize(payload.text, stream=True)
            return _sse_response(stream)
        summary = await client.summarize(payload.text, stream=False)
    except OpenAIClientError as exc:
        LOGGER.exception("Summarization failed: %s", exc)
        raise HTTPException(status_code=502, detail="Unable to contact language model") from exc
    return JSONResponse(_model_to_dict(SummarizeResponse(summary=summary)))


@app.post("/api/triage", response_model=TriageResponse)
async def triage(payload: TriageRequest, client: LLMClientDep) -> JSONResponse | StreamingResponse:
    try:
        if payload.stream:
            stream = await client.triage(payload.text, stream=True)
            return _sse_response(stream)
        questions = await client.triage(payload.text, stream=False)
    except OpenAIClientError as exc:
        LOGGER.exception("Triage failed: %s", exc)
        raise HTTPException(status_code=502, detail="Unable to contact language model") from exc
    return JSONResponse(_model_to_dict(TriageResponse(questions=questions)))


@app.get("/healthz")
async def healthcheck() -> dict[str, str]:
    return {"status": "ok"}
