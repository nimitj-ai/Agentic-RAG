from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def create_vector_store():
    """Create the active vector-store implementation (PGVector)."""
    from app.infrastructure.vector_store.pgvector_store import PGVectorStore
    return PGVectorStore()
