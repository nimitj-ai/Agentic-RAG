"""
High-level PGVector client that mirrors the MilvusClient interface.
Drop-in replacement — all downstream code (KnowledgeGraph, etc.) works unchanged.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional

from app.infrastructure.vector_store.pgvector_store import PGVectorStore

logger = logging.getLogger(__name__)


class PGVectorClient:
    """High-level PGVector client that replaces MilvusClient with identical API."""

    def __init__(self, store: PGVectorStore | None = None) -> None:
        self.store = store or PGVectorStore()
        self.store.connect()

    # ---- Chunk Operations ----

    def insert_chunks(self, chunks: List[dict[str, Any]]) -> dict[str, Any]:
        """Insert chunk records into PGVector."""
        return self.store.insert_chunks(chunks)

    def search_chunks(
        self,
        embedding: list[float],
        limit: int = 5,
        filter_expr: str | None = None,
    ) -> list[dict[str, Any]]:
        """Find similar chunks for a query embedding."""
        return self.store.search_chunks(embedding, limit=limit, filter_expr=filter_expr)

    # ---- Entity Operations ----

    def insert_entities(self, entities: List[dict[str, Any]]) -> dict[str, Any]:
        """Insert entity records into PGVector."""
        return self.store.insert_entities(entities)

    def search_entities(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Find similar entities for a query embedding."""
        return self.store.search_entities(embedding, limit=limit)

    # ---- Relationship Operations ----

    def insert_relationship(self, relationships: list[dict[str, Any]]) -> dict[str, Any]:
        """Insert relationship records into PGVector."""
        return self.store.insert_relationships(relationships)

    def search_relationships(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Find similar relationships for a query embedding."""
        return self.store.search_relationships(embedding, limit=limit)

    def get_relationships_by_source(self, source_entity: str) -> list[dict[str, Any]]:
        """Query relationships where source_entity matches."""
        return self.store.get_relationships_by_source(source_entity)

    def get_relationships_by_target(self, target_entity: str) -> list[dict[str, Any]]:
        """Query relationships where target_entity matches."""
        return self.store.get_relationships_by_target(target_entity)

    # ---- Lifecycle ----

    def close(self) -> None:
        """Disconnect from the backend."""
        self.store.disconnect()
