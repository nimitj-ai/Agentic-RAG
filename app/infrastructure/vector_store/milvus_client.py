from __future__ import annotations

import logging
from typing import Any, List

from app.infrastructure.vector_store.base import VectorStore
from app.infrastructure.vector_store.factory import create_vector_store

logger = logging.getLogger(__name__)


class MilvusClient:
    """High-level Milvus client that depends on the vector-store abstraction."""

    CHUNK_COLLECTION = "document_chunks"
    ENTITY_COLLECTION = "entities"
    RELATIONSHIP_COLLECTION = "relationships"

    def __init__(self, vector_store: VectorStore | None = None) -> None:
        self.vector_store = vector_store or create_vector_store()
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        try:
            self.vector_store.connect()

            collections = [
            (
                self.CHUNK_COLLECTION,
                {
                    "description": "Document chunk embeddings",
                    "embedding_dim": 384,
                },
            ),
            (
                self.ENTITY_COLLECTION,
                {
                    "description": "Knowledge Graph Entities",
                    "embedding_dim": 384,
                },
            ),
            (
                self.RELATIONSHIP_COLLECTION,
                {
                    "description": "Knowledge Graph Relationships",
                    "embedding_dim": 384,
                },
            ),
        ]

            for collection_name, schema in collections:

                if not self.vector_store.has_collection(collection_name):

                    self.vector_store.create_collection(
                        collection_name,
                        schema,
                    )

                    self.vector_store.create_index(
                        collection_name,
                        field_name="vector",
                    )

                self.vector_store.load_collection(collection_name)

        except RuntimeError as exc:
            logger.warning("Milvus initialization unavailable: %s", exc)

        except Exception as exc:
            logger.warning("Milvus initialization failed: %s", exc)
    def insert_chunks(self, chunks):
        """Insert chunk records into the collection."""
        inserted = self.vector_store.insert(self.CHUNK_COLLECTION, chunks)
        return {"inserted_count": inserted}
    
    def insert_entities(self, entities: List[dict[str,Any]]) -> dict[str,Any]:

        inserted=self.vector_store.insert(
            self.ENTITY_COLLECTION,
            entities,
        )
        return {
            "inserted_count": inserted
        }
    def insert_relationship(
            self,
            relationship: list[dict[str,Any]],
    )->dict[str,Any]:
        inserted = self.vector_store.insert(
            self.RELATIONSHIP_COLLECTION,
            relationship
        )
        return {
            "inserted_count":inserted
        }
    def search_chunks(self, embedding: list[float], limit: int = 5, filter_expr: str | None = None) -> list[dict[str, Any]]:
        """Find similar chunks for a query embedding."""
        if hasattr(self.vector_store, "search"):
            try:
                return self.vector_store.search(self.CHUNK_COLLECTION, embedding, limit=limit, filter_expr=filter_expr)
            except TypeError:
                return self.vector_store.search(self.CHUNK_COLLECTION, embedding, limit=limit)
        return []

    def search_entities(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Find similar entities for a query embedding."""
        return self.vector_store.search(self.ENTITY_COLLECTION, embedding, limit=limit)

    def search_relationships(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Find similar relationships for a query embedding."""
        return self.vector_store.search(self.RELATIONSHIP_COLLECTION, embedding, limit=limit)

    def get_relationships_by_source(self, source_entity: str) -> list[dict[str, Any]]:
        """Query relationships where source_entity matches."""
        try:
            results = self.vector_store.query(
                self.RELATIONSHIP_COLLECTION,
                filter={"source_entity": source_entity},
                output_fields=["*"],
            )
            return results or []
        except Exception:
            return []

    def get_relationships_by_target(self, target_entity: str) -> list[dict[str, Any]]:
        """Query relationships where target_entity matches."""
        try:
            results = self.vector_store.query(
                self.RELATIONSHIP_COLLECTION,
                filter={"target_entity": target_entity},
                output_fields=["*"],
            )
            return results or []
        except Exception:
            return []

    def load_collection(self) -> bool:
        """Load the collection into memory."""
        return self.vector_store.load_collection(self.CHUNK_COLLECTION)

    def flush(self) -> bool:
        """Flush pending writes."""
        return self.vector_store.flush(self.CHUNK_COLLECTION)

    def close(self) -> None:
        """Disconnect from the backend."""
        self.vector_store.disconnect()

