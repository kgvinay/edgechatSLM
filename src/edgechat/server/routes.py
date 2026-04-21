from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from edgechat.observability.correlation import set_request_id
from edgechat.observability.logging import get_logger
from edgechat.observability.metrics import (
    record_ttft,
    track_request_duration,
    track_tokens,
)
from edgechat.observability.tracing import trace_span

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

router = APIRouter()
logger = get_logger("edgechat.server.routes")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "edgechat-1.5b-instruct"
    messages: list[ChatMessage]
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    stream: bool = False
    stop: list[str] | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str


class ModelsResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readiness")
async def readiness(request: Request) -> JSONResponse:
    engine = request.app.state.llm_engine if hasattr(request.app.state, "llm_engine") else None
    if engine is not None:
        return JSONResponse({"status": "ready"}, status_code=200)
    return JSONResponse({"status": "not_ready"}, status_code=503)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: ChatCompletionRequest, http_request: Request) -> JSONResponse | EventSourceResponse:
    request_id = str(uuid.uuid4())
    set_request_id(request_id)
    start_time = time.time()

    logger.info("chat_completion_request", model=request.model, stream=request.stream, request_id=request_id)

    if request.stream:
        return EventSourceResponse(
            _stream_completion(request, request_id, start_time),
            media_type="text/event-stream",
        )

    with trace_span("chat_completion", request_id=request_id):
        response = await _generate_completion(request, request_id, start_time)

    duration = time.time() - start_time
    track_request_duration(duration)
    return JSONResponse(content=response.model_dump())


async def _generate_completion(
    request: ChatCompletionRequest,
    request_id: str,
    start_time: float,
) -> ChatCompletionResponse:
    engine = _get_engine()
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    prompt_tokens = sum(len(m.content.split()) for m in request.messages)

    result = await engine.generate(
        messages=messages,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
    )

    completion_tokens = len(result.split())
    track_tokens(prompt_tokens, completion_tokens)

    return ChatCompletionResponse(
        id=f"chatcmpl-{request_id}",
        created=int(start_time),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=result),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


async def _stream_completion(
    request: ChatCompletionRequest,
    request_id: str,
    start_time: float,
) -> AsyncIterator[dict]:
    engine = _get_engine()
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    prompt_tokens = sum(len(m.content.split()) for m in request.messages)

    first_token = True
    async for token in await engine.generate_stream(
        messages=messages,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stop=request.stop,
    ):
        if first_token:
            ttft = time.time() - start_time
            record_ttft(ttft)
            first_token = False

        yield {
            "id": f"chatcmpl-{request_id}",
            "object": "chat.completion.chunk",
            "created": int(start_time),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": token},
                    "finish_reason": None,
                }
            ],
        }

    yield {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(start_time),
        "model": request.model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    track_tokens(prompt_tokens, 0)


@router.get("/v1/models")
async def list_models() -> ModelsResponse:
    return ModelsResponse(
        data=[
            ModelInfo(
                id="edgechat-1.5b-instruct",
                object="model",
                created=0,
                owned_by="edgechat",
            )
        ]
    )


def _get_engine():
    from edgechat.server.engine import get_engine as _get
    return _get()
