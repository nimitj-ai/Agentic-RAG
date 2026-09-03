import logging
from typing import List
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.conversation import (
    ConversationDetailResponse,
    ConversationSummaryResponse,
    CreateConversationRequest,
)
from app.services.memory_service import hybrid_memory_manager

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/conversations", tags=["Conversations"])


@router.get("", response_model=List[ConversationSummaryResponse])
async def list_recent_conversations(
    user_id: str = Query("default_user", description="User ID filter"),
    limit: int = Query(10, ge=1, le=50, description="Max conversations to retrieve"),
    db: AsyncSession = Depends(get_db),
):
    """Retrieve the latest conversations for a user (ordered by recent activity)."""
    conversations = await ConversationRepository.get_recent_conversations(
        db, user_id=user_id, limit=limit
    )
    return conversations


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation_detail(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Fetch a single conversation detail with full message history."""
    conversation = await ConversationRepository.get_conversation_by_id(
        db, conversation_id, include_messages=True
    )
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )
    return conversation


@router.post("", response_model=ConversationSummaryResponse, status_code=status.HTTP_201_CREATED)
async def create_new_conversation(
    request: CreateConversationRequest,
    db: AsyncSession = Depends(get_db),
):
    """Create a new conversation session."""
    conversation = await ConversationRepository.create_conversation(
        db,
        title=request.title or "New Conversation",
        user_id=request.user_id or "default_user",
    )
    return conversation


@router.delete("/{conversation_id}")
async def delete_conversation_session(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Delete a conversation by ID from PostgreSQL and invalidate its Redis cache entry."""
    deleted = await ConversationRepository.delete_conversation(db, conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found.",
        )

    # Invalidate Redis Cache
    await hybrid_memory_manager.invalidate_cache(conversation_id)

    return {"success": True, "message": f"Conversation '{conversation_id}' deleted successfully."}
