"""
OpenAI-compatible chat completions endpoint.
This allows OpenWebUI (and any OpenAI-compatible client) to connect
to our Fintech RAG backend as if it were an OpenAI API server.
"""
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.rag.service import rag_agent

logger = logging.getLogger(__name__)
router = APIRouter(tags=["OpenAI Compatible"])


# ─── OpenAI-Compatible Request/Response Schemas ──────────────

class ChatMessage(BaseModel):
    role: str = "user"
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: str = "fintech-rag"
    messages: List[ChatMessage] = Field(default_factory=list)
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2048
    stream: Optional[bool] = False


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "fintech-rag"


# ─── Endpoints ──────────────────────────────────────────────


@router.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": "fintech-rag",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "fintech-rag-system",
                "permission": [],
                "root": "fintech-rag",
                "parent": None,
            }
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    OpenAI-compatible chat completions endpoint.
    Translates OpenAI format → RAG pipeline → OpenAI format response.
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="Messages cannot be empty.")

    # Extract the last user message as the question
    question = ""
    conversation_history = []
    for msg in request.messages:
        if msg.role == "user":
            question = msg.content
        conversation_history.append({"role": msg.role, "content": msg.content})

    if not question.strip():
        raise HTTPException(status_code=400, detail="No user message found.")

    # Generate a conversation ID from the session
    conv_id = f"openwebui-{uuid.uuid4().hex[:8]}"

    if request.stream:
        return StreamingResponse(
            _stream_response(db, question, conv_id),
            media_type="text/event-stream",
        )
    else:
        # Non-streaming response
        result = await rag_agent.process_query(db, question, conv_id)
        answer = result.get("answer", "")

        response = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": answer,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": len(question.split()),
                "completion_tokens": len(answer.split()),
                "total_tokens": len(question.split()) + len(answer.split()),
            },
        }
        return response


async def _stream_response(db: AsyncSession, question: str, conv_id: str):
    """Generator for SSE streaming in OpenAI format."""
    try:
        result = await rag_agent.process_query(db, question, conv_id)
        answer = result.get("answer", "")

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

        # Stream the answer in chunks
        chunk_size = 20
        for i in range(0, len(answer), chunk_size):
            token_chunk = answer[i : i + chunk_size]
            chunk_data = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "fintech-rag",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token_chunk},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk_data)}\n\n"

        # Send finish chunk
        finish_data = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "fintech-rag",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
        yield f"data: {json.dumps(finish_data)}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        logger.error(f"Error in OpenAI-compatible streaming: {e}")
        error_data = {
            "error": {
                "message": str(e),
                "type": "internal_error",
                "code": "internal_error",
            }
        }
        yield f"data: {json.dumps(error_data)}\n\n"
