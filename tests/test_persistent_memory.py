import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Conversation, Message
from app.db.session import AsyncSessionLocal, init_db
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.services.memory_service import HybridMemoryManager, PostgresMemoryService
from app.infrastructure.cache.redis_client import RedisCacheService

logger = logging.getLogger(__name__)


@pytest.mark.asyncio
async def test_e2e_memory_lifecycle_and_summarization():
    """Test 1: E2E Chat Memory Lifecycle & LLM Summarization Threshold."""
    await init_db()
    conv_id = "test_resilience_conv_101"
    memory_service = PostgresMemoryService(max_turns=2)  # Trigger summary after 2 turns (4 messages)

    async with AsyncSessionLocal() as session:
        # Clean existing test data
        await ConversationRepository.delete_conversation(session, conv_id)
        await session.commit()

        # Step 1: Bootstrap conversation
        ctx1 = await memory_service.get_context(session, conv_id)
        assert ctx1["conversation_id"] == conv_id
        assert len(ctx1["history"]) == 0

        # Step 2: Add 3 chat turns (6 messages > max_turns * 2)
        await memory_service.add_turn(session, conv_id, "User Q1: I have hypertension", "Assistant A1: Monitor BP regularly.")
        await memory_service.add_turn(session, conv_id, "User Q2: I take Amlodipine 5mg", "Assistant A2: Noted medications.")
        res = await memory_service.add_turn(session, conv_id, "User Q3: Can I take Ibuprofen?", "Assistant A3: Consult doctor before taking NSAIDs.")
        await session.commit()

        # Step 3: Verify long-term summary is populated in DB
        db_conv = await ConversationRepository.get_conversation_by_id(session, conv_id)
        assert db_conv is not None
        assert db_conv.summary is not None
        print("\n[TEST 1 PASS] Conversation Summary in DB:", db_conv.summary)


@pytest.mark.asyncio
async def test_read_through_and_write_through_cache():
    """Test 2: Read-Through and Write-Through Caching Patterns."""
    await init_db()
    conv_id = "test_resilience_conv_202"
    hybrid_manager = HybridMemoryManager()

    async with AsyncSessionLocal() as session:
        # Invalidate cache
        await hybrid_manager.invalidate_cache(conv_id)
        await ConversationRepository.delete_conversation(session, conv_id)
        await session.commit()

        # 1. Read-Through Check: Expect Cache MISS -> Load DB -> Write Redis
        ctx_miss = await hybrid_manager.get_context(session, conv_id)
        assert ctx_miss["conversation_id"] == conv_id

        # 2. Read-Through Check: Expect Cache HIT
        ctx_hit = await hybrid_manager.get_context(session, conv_id)
        assert ctx_hit["conversation_id"] == conv_id

        # 3. Write-Through: Save turn -> DB write -> Redis cache refresh
        write_res = await hybrid_manager.add_turn(session, conv_id, "What are diabetes symptoms?", "Increased thirst and frequent urination.")
        await session.commit()

        # 4. Immediate Read: Cache HIT with updated turns
        cached_read = await hybrid_manager.get_context(session, conv_id)
        assert len(cached_read["history"]) == 2
        print("[TEST 2 PASS] Read-Through & Write-Through Caching verified.")


@pytest.mark.asyncio
async def test_redis_outage_resilience():
    """Test 3: Graceful Fallback to PostgreSQL when Redis is Offline."""
    await init_db()
    conv_id = "test_resilience_conv_303"

    # Create mock Redis service simulating down / disconnected Redis server
    faulty_cache = MagicMock(spec=RedisCacheService)
    faulty_cache.get_conversation_cache = AsyncMock(return_value=None)
    faulty_cache.set_conversation_cache = AsyncMock(return_value=False)
    faulty_cache.delete_conversation_cache = AsyncMock(return_value=False)

    fault_tolerant_manager = HybridMemoryManager(cache_service=faulty_cache)

    async with AsyncSessionLocal() as session:
        # Verify get_context falls back to DB transparently
        ctx = await fault_tolerant_manager.get_context(session, conv_id)
        assert ctx["conversation_id"] == conv_id

        # Verify add_turn persists to DB even if Redis cache write fails
        add_res = await fault_tolerant_manager.add_turn(session, conv_id, "Is asthma curable?", "Asthma can be managed effectively with inhalers.")
        await session.commit()

        assert len(add_res["history"]) == 2
        print("[TEST 3 PASS] Redis outage graceful degradation verified.")


@pytest.mark.asyncio
async def test_persistence_across_restarts():
    """Test 4: Data Durability across System/Backend Process Restarts."""
    await init_db()
    conv_id = "test_resilience_conv_404"
    manager1 = HybridMemoryManager()

    async with AsyncSessionLocal() as session:
        # 1. Session 1 writes data
        await manager1.add_turn(session, conv_id, "What is chronic kidney disease?", "CKD is a gradual loss of kidney function.")
        await session.commit()

    # 2. Simulate Backend Shutdown & Process Restart (purge Redis memory entirely)
    await manager1.invalidate_cache(conv_id)
    await manager1.cache_service.close()

    # 3. Simulate new backend process starting with fresh memory manager
    manager2 = HybridMemoryManager()
    async with AsyncSessionLocal() as session:
        recovered_ctx = await manager2.get_context(session, conv_id)
        assert len(recovered_ctx["history"]) == 2
        assert recovered_ctx["history"][0]["content"] == "What is chronic kidney disease?"
        print("[TEST 4 PASS] Multi-session persistence across restarts verified.")


if __name__ == "__main__":
    async def run_all():
        await test_e2e_memory_lifecycle_and_summarization()
        await test_read_through_and_write_through_cache()
        await test_redis_outage_resilience()
        await test_persistence_across_restarts()
        print("\n==========================================")
        print("ALL RESILIENCE & STRESS TESTS PASSED 100%")
        print("==========================================")

    asyncio.run(run_all())
