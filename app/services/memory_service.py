import json
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.llm.factory import create_llm_client
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.infrastructure.cache.redis_client import RedisCacheService, redis_cache

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = """You are a Memory Summarizer for a financial AI assistant.
Update the Conversation Summary based on the new removed chat turn.
The Conversation Summary should capture ONLY long-term relevant information (goals, preferences, decisions, facts, ongoing projects, constraints).
Do NOT include casual greetings, small talk, or repeated information.
Merge related information instead of appending duplicates. Maintain the exact JSON structure.

Current Summary:
{current_summary}

Removed Chat Turn:
User: {user_msg}
Assistant: {assistant_msg}

Return ONLY valid JSON matching this structure:
{{
    "Goals": [],
    "Preferences": [],
    "Ongoing Projects": [],
    "Important Decisions": [],
    "Constraints": [],
    "Other Relevant Facts": []
}}
"""

DEFAULT_SUMMARY = {
    "Goals": [],
    "Preferences": [],
    "Ongoing Projects": [],
    "Important Decisions": [],
    "Constraints": [],
    "Other Relevant Facts": [],
}


class BaseMemoryService(ABC):
    """Abstract interface defining standard operations for conversation memory services."""

    @abstractmethod
    async def get_context(
        self, session: AsyncSession, conversation_id: str
    ) -> Dict[str, Any]:
        """Retrieve conversation context (history list and summary dict)."""
        pass

    @abstractmethod
    async def add_turn(
        self,
        session: AsyncSession,
        conversation_id: str,
        user_msg: str,
        assistant_msg: str,
    ) -> Dict[str, Any]:
        """Append a user/assistant turn to the conversation and handle memory updates."""
        pass


class PostgresMemoryService(BaseMemoryService):
    """Database-backed persistent memory service utilizing PostgreSQL / SQLite."""

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self.llm_client = create_llm_client()

    async def get_context(
        self, session: AsyncSession, conversation_id: str
    ) -> Dict[str, Any]:
        """Fetch chat history and summary from database. Create conversation if absent."""
        conversation = await ConversationRepository.get_conversation_by_id(
            session, conversation_id, include_messages=True
        )

        if not conversation:
            # Auto-create conversation if it does not exist
            conversation = await ConversationRepository.create_conversation(
                session,
                conversation_id=conversation_id,
                title="New Conversation",
            )
            history = []
            summary = conversation.summary or DEFAULT_SUMMARY
        else:
            history = [
                {"role": msg.role, "content": msg.content}
                for msg in conversation.messages
            ]
            summary = conversation.summary or DEFAULT_SUMMARY

        return {
            "conversation_id": conversation.id,
            "title": conversation.title,
            "history": history,
            "summary": summary,
        }

    async def add_turn(
        self,
        session: AsyncSession,
        conversation_id: str,
        user_msg: str,
        assistant_msg: str,
    ) -> Dict[str, Any]:
        """Save chat turn to DB. Perform title generation and sliding window summarization if limit exceeded."""
        # 1. Ensure conversation exists
        conversation = await ConversationRepository.get_conversation_by_id(
            session, conversation_id, include_messages=True
        )
        if not conversation:
            conversation = await ConversationRepository.create_conversation(
                session,
                conversation_id=conversation_id,
                title="New Conversation",
            )

        # Auto-update title if default
        if conversation.title == "New Conversation" and user_msg:
            auto_title = user_msg[:30].strip() + ("..." if len(user_msg) > 30 else "")
            await ConversationRepository.update_title(session, conversation_id, auto_title)

        # 2. Persist user and assistant messages
        await MessageRepository.add_message(session, conversation_id, "user", user_msg)
        await MessageRepository.add_message(session, conversation_id, "assistant", assistant_msg)

        # 3. Reload full message list to evaluate sliding window limit
        messages = await MessageRepository.get_messages_by_conversation(
            session, conversation_id
        )

        current_summary = conversation.summary or DEFAULT_SUMMARY

        # 4. Check if messages exceed max_turns * 2 (e.g. > 20 messages)
        max_messages = self.max_turns * 2
        if len(messages) > max_messages:
            # Oldest turn to summarize (first user msg & first assistant msg)
            oldest_user = messages[0]
            oldest_assistant = messages[1]

            current_summary = await self._update_summary_llm(
                current_summary, oldest_user.content, oldest_assistant.content
            )

            # Persist updated summary to DB
            await ConversationRepository.update_summary(
                session, conversation_id, current_summary
            )

        history = [
            {"role": msg.role, "content": msg.content} for msg in messages
        ]

        return {
            "conversation_id": conversation_id,
            "history": history,
            "summary": current_summary,
        }

    async def _update_summary_llm(
        self, current_summary: dict, user_msg: str, assistant_msg: str
    ) -> dict:
        """Call Groq LLM to incrementally update long-term conversation summary JSON."""
        try:
            prompt = SUMMARY_PROMPT.format(
                current_summary=json.dumps(current_summary, indent=2),
                user_msg=user_msg,
                assistant_msg=assistant_msg,
            )
            response = self.llm_client.chat(
                system_prompt="You are a strict JSON summarizer. Return ONLY JSON.",
                user_prompt=prompt,
            )

            start_idx = response.find("{")
            end_idx = response.rfind("}")
            if start_idx != -1 and end_idx != -1:
                json_str = response[start_idx : end_idx + 1]
                updated_summary = json.loads(json_str)
                logger.info("Successfully updated database long-term memory summary via LLM.")
                return updated_summary
            else:
                logger.error("No valid JSON found in LLM memory summarization response.")
                return current_summary
        except Exception as e:
            logger.error(f"Failed to update database memory summary via LLM: {e}")
            return current_summary


class HybridMemoryManager(BaseMemoryService):
    """Hybrid memory manager implementing Read-Through and Write-Through caching between Redis and PostgreSQL."""

    def __init__(
        self,
        postgres_service: Optional[PostgresMemoryService] = None,
        cache_service: Optional[RedisCacheService] = None,
    ):
        self.postgres_service = postgres_service or PostgresMemoryService()
        self.cache_service = cache_service or redis_cache

    async def get_context(
        self, session: AsyncSession, conversation_id: str
    ) -> Dict[str, Any]:
        """Read-Through Strategy: Check Redis cache first. If MISS, query DB and populate Redis."""
        # 1. Read-Through Check in Redis
        cached_context = await self.cache_service.get_conversation_cache(conversation_id)
        if cached_context:
            logger.info(f"Read-Through Cache HIT for conversation {conversation_id}")
            return cached_context

        # 2. Cache MISS: Load from Database
        logger.info(f"Read-Through Cache MISS for conversation {conversation_id}. Fetching from DB...")
        db_context = await self.postgres_service.get_context(session, conversation_id)

        # 3. Store back in Redis cache
        if db_context:
            await self.cache_service.set_conversation_cache(conversation_id, db_context)

        return db_context

    async def add_turn(
        self,
        session: AsyncSession,
        conversation_id: str,
        user_msg: str,
        assistant_msg: str,
    ) -> Dict[str, Any]:
        """Write-Through Strategy: Persist to Database first, then update Redis cache."""
        # 1. Write to PostgreSQL Database
        updated_context = await self.postgres_service.add_turn(
            session, conversation_id, user_msg, assistant_msg
        )

        # 2. Write-Through to Redis Cache
        if updated_context:
            await self.cache_service.set_conversation_cache(conversation_id, updated_context)

        return updated_context

    async def invalidate_cache(self, conversation_id: str) -> bool:
        """Explicitly purge cached entry from Redis."""
        return await self.cache_service.delete_conversation_cache(conversation_id)


# Global singleton instance
hybrid_memory_manager = HybridMemoryManager()
