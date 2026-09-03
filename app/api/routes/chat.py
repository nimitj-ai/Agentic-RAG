import json
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.rag.service import rag_agent
from app.rag.prompt_parser import PromptParser
from app.rag.tiered_retriever import TieredRetriever

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chat", tags=["Chat"])


class ChatRequest(BaseModel):
    question: str
    conversation_id: Optional[str] = None
    session_id: Optional[str] = "default"


@router.post("")
async def chat(request: ChatRequest, db: AsyncSession = Depends(get_db)):
    """Chat endpoint supporting SSE streaming with conversation-centric document retrieval."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    conv_id = request.conversation_id or request.session_id or "default"

    # Initialize tiered retriever using the underlying knowledge graph retriever
    tiered_retriever = TieredRetriever(retriever_service=rag_agent.kg)

    # Streaming mode using SSE
    async def event_generator():
        try:
            # 1. Perform tiered retrieval (Explicit Mentions -> Conversation Docs -> Global KB)
            retrieval_out = await tiered_retriever.retrieve(
                session=db,
                prompt=request.question,
                conversation_id=conv_id,
            )

            # 2. Process query with rag_agent (CrewAI or fallback)
            res = await rag_agent.process_query(db, request.question, conv_id)
            
            strategy = retrieval_out.get("retrieval_source") or res.get("retrieval_strategy", "vector")
            citations = res.get("citations", [])  # Now rich citation objects
            answer = res.get("answer", "")
            active_conv_id = res.get("conversation_id", conv_id)

            parsed_prompt = retrieval_out.get("parsed_prompt")
            parsed_mentions = parsed_prompt.explicit_filenames if parsed_prompt else []

            # Send metadata header with rich citations
            meta = {
                "type": "metadata",
                "conversation_id": active_conv_id,
                "retrieval_strategy": strategy,
                "citations": citations,  # Rich citation objects with doc_id, doc_name, page, chunk_id, score
                "parsed_mentions": parsed_mentions,
            }
            yield f"data: {json.dumps(meta)}\n\n"

            # Stream chunks of the answer
            chunk_size = 20
            for i in range(0, len(answer), chunk_size):
                token_chunk = answer[i:i + chunk_size]
                chunk_data = {"type": "content", "content": token_chunk}
                yield f"data: {json.dumps(chunk_data)}\n\n"

            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as e:
            logger.error(f"Error in chat streaming: {e}")
            err_data = {"type": "error", "error": str(e)}
            yield f"data: {json.dumps(err_data)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
