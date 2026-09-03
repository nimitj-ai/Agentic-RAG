from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MessageResponse(BaseModel):
    """Pydantic schema for message response payloads."""
    id: str
    conversation_id: str
    role: str
    content: str
    timestamp: datetime

    class Config:
        from_attributes = True


class ConversationSummaryResponse(BaseModel):
    """Pydantic schema for conversation list/summary items in sidebar."""
    id: str
    user_id: str
    title: str
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ConversationDetailResponse(BaseModel):
    """Pydantic schema for detailed conversation view with message history."""
    id: str
    user_id: str
    title: str
    summary: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime
    messages: List[MessageResponse] = []

    class Config:
        from_attributes = True


class CreateConversationRequest(BaseModel):
    """Pydantic schema for creating a new conversation."""
    title: Optional[str] = "New Conversation"
    user_id: Optional[str] = "default_user"
