import json
import logging
from typing import Any, Dict, Optional
import redis.asyncio as redis
from app.core.settings import Settings

logger = logging.getLogger(__name__)


class RedisCacheService:
    """Async Redis cache manager for fast conversation context retrieval."""

    def __init__(self, redis_url: str = Settings.REDIS_URL, default_ttl: int = Settings.REDIS_TTL_SECONDS):
        self.redis_url = redis_url
        self.default_ttl = default_ttl
        self._client: Optional[redis.Redis] = None

    async def get_client(self) -> Optional[redis.Redis]:
        """Lazy initialization of async Redis client."""
        if self._client is None:
            try:
                self._client = redis.from_url(
                    self.redis_url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=2.0,
                    socket_timeout=2.0,
                )
            except Exception as e:
                logger.warning(f"Failed to initialize Redis client: {e}")
                return None
        return self._client

    def _format_key(self, conversation_id: str) -> str:
        """Format cache key using standardized namespace format: conversation:{id}."""
        return f"conversation:{conversation_id}"

    async def get_conversation_cache(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve conversation context from Redis cache and refresh TTL on hit."""
        client = await self.get_client()
        if not client:
            return None

        key = self._format_key(conversation_id)
        try:
            raw_data = await client.get(key)
            if raw_data:
                logger.info(f"Cache HIT for key: {key}")
                # Refresh TTL on cache read
                await client.expire(key, self.default_ttl)
                return json.loads(raw_data)
            logger.info(f"Cache MISS for key: {key}")
            return None
        except Exception as e:
            logger.warning(f"Redis get failed for key {key}: {e}. Falling back cleanly.")
            return None

    async def set_conversation_cache(
        self,
        conversation_id: str,
        data: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        """Serialize and store conversation context in Redis with TTL expiration."""
        client = await self.get_client()
        if not client:
            return False

        key = self._format_key(conversation_id)
        ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl

        try:
            serialized_data = json.dumps(data)
            await client.set(key, serialized_data, ex=ttl)
            logger.info(f"Successfully cached key {key} with TTL={ttl}s")
            return True
        except Exception as e:
            logger.warning(f"Redis set failed for key {key}: {e}")
            return False

    async def delete_conversation_cache(self, conversation_id: str) -> bool:
        """Invalidate and remove a conversation cache entry."""
        client = await self.get_client()
        if not client:
            return False

        key = self._format_key(conversation_id)
        try:
            await client.delete(key)
            logger.info(f"Invalidated cache key: {key}")
            return True
        except Exception as e:
            logger.warning(f"Redis delete failed for key {key}: {e}")
            return False

    async def close(self) -> None:
        """Close Redis connection pool."""
        if self._client:
            await self._client.close()
            self._client = None
            logger.info("Closed Redis connection pool.")


redis_cache = RedisCacheService()
