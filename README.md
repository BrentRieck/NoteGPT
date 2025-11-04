# Triage Note (NoteGPT)

This service exposes clinical summarization and nurse-triage question generation
endpoints backed by OpenAI's Chat Completions API. It is a FastAPI application
that accepts raw clinical notes and returns either a cohesive narrative summary
or a prioritized list of follow-up questions.

## Features

- **Summarization** – Converts free-text notes into concise narrative summaries
  without SOAP formatting.
- **Triage questions** – Generates prioritized clarifying questions a nurse can
  ask next.
- **Streaming** – Optional Server-Sent Events (SSE) streaming for incremental
  responses.
- **Deployment ready** – Designed to deploy to Render or any container platform.
- **Privacy aware** – Does not log protected health information and relies on
  environment variables for credentials.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

### Environment variables

| Name | Description |
| ---- | ----------- |
| `OPENAI_API_KEY` | **Required.** OpenAI API key with access to the desired model. |
| `OPENAI_MODEL` | Optional. Model identifier (defaults to `gpt-4o-mini`). |
| `OPENAI_BASE_URL` | Optional. Override base URL (for Azure OpenAI, etc.). |

Refer to [OpenAI's API keys guide](https://platform.openai.com/account/api-keys)
for key management. Never commit your API keys to version control.

## Running the API

Start the development server with uvicorn:

```bash
uvicorn app.main:app --reload
```

The API exposes two POST endpoints:

- `POST /api/summarize` → `{ "summary": "..." }`
- `POST /api/triage` → `{ "questions": ["...", "..."] }`

Request body schema:

```json
{
  "text": "raw clinical note",
  "stream": false
}
```

Set `"stream": true` to receive an SSE stream (`text/event-stream`). Each event
contains partial content and concludes with a `[DONE]` message.

A lightweight health check is available at `GET /healthz`.

## Testing

Run the test suite with:

```bash
pytest
```

## Deployment (Render example)

1. Create a new Render Web Service pointing to this repository.
2. Set `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_BASE_URL` (if needed) in the
   Render dashboard under **Environment**.
3. Configure the start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
4. Optionally configure auto-scaling and observability per your compliance
   policies.

## Privacy and Compliance

- Do not log raw note content or model outputs that contain PHI.
- Rotate API keys regularly and use per-environment secrets storage.
- Review OpenAI's [HIPAA guidance](https://openai.com/policies/hipaa-readiness)
  and pricing for the selected model to manage operational costs.
- Consider adding request throttling and auditing if deploying to production.
