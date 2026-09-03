import logging
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from app.db.models import Conversation

logger = logging.getLogger(__name__)


class ConversationRepository:
    """Async repository for managing Conversation entities in PostgreSQL/SQLite."""

    @staticmethod
    async def create_conversation(
        session: AsyncSession,
        title: str = "New Conversation",
        user_id: str = "default_user",
        conversation_id: Optional[str] = None,
    ) -> Conversation:
        """Create and persist a new conversation session."""
        conversation_kwargs = {"title": title, "user_id": user_id}
        if conversation_id:
            conversation_kwargs["id"] = conversation_id

        conversation = Conversation(**conversation_kwargs)
        session.add(conversation)
        await session.flush()
        await session.refresh(conversation)
        logger.info(f"Created conversation in DB: id={conversation.id}")
        return conversation

    @staticmethod
    async def get_conversation_by_id(
        session: AsyncSession,
        conversation_id: str,
        include_messages: bool = True,
    ) -> Optional[Conversation]:
        """Fetch a conversation by ID, optionally eager-loading its message history."""
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        if include_messages:
            stmt = stmt.options(selectinload(Conversation.messages))

        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    @staticmethod
    async def get_recent_conversations(
        session: AsyncSession,
        user_id: str = "default_user",
        limit: int = 10,
    ) -> List[Conversation]:
        """Retrieve recent conversations for a user ordered by updated_at descending."""
        stmt = (
            select(Conversation)
            .where(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
            .limit(limit)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def update_summary(
        session: AsyncSession,
        conversation_id: str,
        summary: dict,
    ) -> Optional[Conversation]:
        """Update long-term structured memory summary for a conversation."""
        conversation = await ConversationRepository.get_conversation_by_id(
            session, conversation_id, include_messages=False
        )
        if conversation:
            conversation.summary = summary
            conversation.updated_at = datetime.now(timezone.utc)
            await session.flush()
            logger.info(f"Updated summary for conversation: {conversation_id}")
        return conversation

    @staticmethod
    async def update_title(
        session: AsyncSession,
        conversation_id: str,
        title: str,
    ) -> Optional[Conversation]:
        """Update the display title of a conversation."""
        conversation = await ConversationRepository.get_conversation_by_id(
            session, conversation_id, include_messages=False
        )
        if conversation:
            conversation.title = title
            conversation.updated_at = datetime.now(timezone.utc)
            await session.flush()
            logger.info(f"Updated title for conversation: {conversation_id}")
        return conversation

    @staticmethod
    async def delete_conversation(
        session: AsyncSession,
        conversation_id: str,
    ) -> bool:
        """Delete a conversation by ID (cascades child message deletion)."""
        conversation = await ConversationRepository.get_conversation_by_id(
            session, conversation_id, include_messages=False
        )
        if conversation:
            await session.delete(conversation)
            await session.flush()
            logger.info(f"Deleted conversation from DB: {conversation_id}")
            return True
        return False
