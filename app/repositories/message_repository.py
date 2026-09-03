import logging
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Conversation, Message

logger = logging.getLogger(__name__)


class MessageRepository:
    """Async repository for managing Message entities in PostgreSQL/SQLite."""

    @staticmethod
    async def add_message(
        session: AsyncSession,
        conversation_id: str,
        role: str,
        content: str,
    ) -> Message:
        """Add a message to a conversation and refresh the conversation's updated_at timestamp."""
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            timestamp=datetime.now(timezone.utc),
        )
        session.add(message)

        # Update parent conversation timestamp
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        result = await session.execute(stmt)
        conversation = result.scalar_one_or_none()
        if conversation:
            conversation.updated_at = datetime.now(timezone.utc)

        await session.flush()
        await session.refresh(message)
        logger.info(f"Added message to DB: id={message.id}, role={role}, conv_id={conversation_id}")
        return message

    @staticmethod
    async def get_messages_by_conversation(
        session: AsyncSession,
        conversation_id: str,
        limit: Optional[int] = None,
    ) -> List[Message]:
        """Retrieve messages for a given conversation ordered chronologically."""
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.timestamp.asc())
        )
        if limit:
            stmt = stmt.limit(limit)

        result = await session.execute(stmt)
        return list(result.scalars().all())
