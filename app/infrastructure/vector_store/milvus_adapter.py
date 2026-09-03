from __future__ import annotations
import logging
import os
from typing import Any
from app.infrastructure.vector_store.base import VectorStore
from pymilvus import MilvusClient

logger = logging.getLogger(__name__)


class MilvusAdapter(VectorStore):
    """Concrete adapter for interacting with Milvus."""

    def __init__(self, uri: str = None) -> None:
        if uri is None:
            uri = os.getenv("MILVUS_URI", "http://localhost:19530")
        self.client = MilvusClient(uri)

    def connect(self, **kwargs: Any) -> bool:
        """
        Milvus Lite connects automatically.
        """
        return True
    
    def disconnect(self) -> None:
        """
        Milvus Lite manages its own lifecycle 
        """
        pass

    def has_collection(self, collection_name: str) -> bool:
        """
        Check whether a collection already exists.
        """

        collections = self.client.list_collections()

        return collection_name in collections

    def create_collection(self, collection_name: str, schema: dict[str, Any]) -> bool:
       """
        Create a vector collection.
        """
       if self.has_collection(collection_name):
            return True
       self.client.create_collection(
            collection_name=collection_name,
            dimension=schema["embedding_dim"],
            metric_type="COSINE",
            auto_id=True,
            enable_dynamic_field=True,
            )
       return True
    
    def create_index(self, collection_name: str, field_name: str, index_type: str = "AUTOINDEX", metric_type: str = "COSINE") -> bool:
        '''
        Milvus Lite automatically creates indexes.
        '''

        return True

    def load_collection(self, collection_name: str) -> bool:
        try:
            self.client.load_collection(collection_name)
            return True
        except Exception as exc:  # pragma: no cover - depends on environment
            logger.warning("Milvus load failed: %s", exc)
            return False

    def insert(self, collection_name: str, data: list[dict[str, Any]]) -> int:
        """Insert rec into milvus"""
        if not data:
            return 0
        self.client.insert(
            collection_name=collection_name,
            data=data,
        )

        return len(data)

    def search(self, collection_name: str, data: list[float], limit: int = 5, output_fields: list[str] | None = None, filter_expr: str | None = None) -> list[dict[str, Any]]:
        ''' vector similarity search'''
        fields = output_fields or ["chunk_text", "document_id", "chunk_id", "entity_name", "entity_type", "source_entity", "target_entity", "relationship_type", "filename", "conversation_id"]
        raw_res = self.client.search(
            collection_name=collection_name,
            data=[data],
            limit=limit,
            output_fields=fields,
            filter=filter_expr or "",
        )
        
        normalized = []
        for hits in raw_res:
            for hit in hits:
                if isinstance(hit, dict):
                    normalized.append(hit)
                else:
                    entity = getattr(hit, "entity", {}) or {}
                    if hasattr(entity, "to_dict"):
                        entity = entity.to_dict()
                    elif not isinstance(entity, dict):
                        entity = {}
                    
                    doc_item = dict(entity)
                    doc_item["score"] = getattr(hit, "score", getattr(hit, "distance", 0.0))
                    doc_item["id"] = getattr(hit, "id", None)
                    normalized.append(doc_item)
        return normalized

    def query(self, collection_name: str, filter: dict[str, Any] | None = None, output_fields: list[str] | None = None):
        '''
        Query records from a collection.
        '''

        return self.client.query(
            collection_name=collection_name,
            filter="",
            output_fields=output_fields or ["*"],
        )
    def flush(self, collection_name: str | None = None) -> bool:
        '''
        Milvus Lite automatically flushes.
        '''
        return True