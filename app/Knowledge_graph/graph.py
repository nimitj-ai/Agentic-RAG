from typing import Any, List
from app.Knowledge_graph.normalizer import GraphNormalizer
from app.Knowledge_graph.models import ExtractedGraph
from app.infrastructure.vector_store.pgvector_client import PGVectorClient
from app.rag.embedder import DocumentEmbedder

class KnowledgeGraph:
    def __init__(self, pgvector_client: PGVectorClient | None = None):
        self.normalizer = GraphNormalizer()
        self.milvus_client = pgvector_client or PGVectorClient()  # kept attr name for compatibility
        self.embedder = DocumentEmbedder()

    def _normalize_chunk_payload(self, chunks: List[Any] | None, embedding: List[List[float]] | None) -> List[dict[str, Any]]:  # NEW
        if not chunks:  # NEW
            return []  # NEW
        normalized_chunks: List[dict[str, Any]] = []  # NEW
        for index, chunk in enumerate(chunks):  # NEW
            if isinstance(chunk, dict):  # NEW
                chunk_payload = chunk  # NEW
            else:  # NEW
                chunk_payload = {  # NEW
                    "chunk_id": getattr(chunk, "chunk_id", f"chunk-{index}"),  # NEW
                    "document_id": getattr(chunk, "document_id", "unknown"),  # NEW
                    "chunk_text": getattr(chunk, "text", getattr(chunk, "chunk_text", "")),  # NEW
                    "metadata": getattr(chunk, "metadata", {}),  # NEW
                }  # NEW
            embedding_vector = None  # NEW
            if embedding and index < len(embedding):  # NEW
                embedding_vector = embedding[index]  # NEW
            if embedding_vector is None:  # NEW
                embedding_vector = self.embedder.embed_chunks([chunk_payload.get("chunk_text", "")])[0]  # NEW
            normalized_chunks.append(  # NEW
                {  # NEW
                    "chunk_id": chunk_payload.get("chunk_id", f"chunk-{index}"),  # NEW
                    "document_id": chunk_payload.get("document_id", "unknown"),  # NEW
                    "chunk_text": chunk_payload.get("chunk_text") or chunk_payload.get("text", ""),  # NEW
                    "vector": embedding_vector,  # NEW
                    "metadata": chunk_payload.get("metadata", {}),  # NEW
                }  # NEW
            )  # NEW
        return normalized_chunks  # NEW

    def ingest_document(  # UPDATED
        self,  # UPDATED
        graph: ExtractedGraph | dict[str, Any] | list[dict[str, Any]],  # UPDATED
        chunks: List[Any] | None = None,  # UPDATED
        embedding: List[List[float]] | None = None,  # UPDATED
    ) -> Any:  # UPDATED
        if isinstance(graph, ExtractedGraph):  # UPDATED
            normalized_graph = self.normalizer.normalize(graph)  # UPDATED
        else:  # UPDATED
            normalized_graph = graph  # UPDATED

        chunk_payload = self._normalize_chunk_payload(chunks, embedding)  # NEW
        entity_payload = []  # NEW
        relationship_payload = []  # NEW

        if isinstance(normalized_graph, ExtractedGraph):  # NEW
            entity_names = [e.entity_name for e in normalized_graph.entities]
            entity_vectors = self.embedder.embed_chunks(entity_names) if entity_names else []

            for i, entity in enumerate(normalized_graph.entities):  # NEW
                entity_payload.append(  # NEW
                    {  # NEW
                        "entity_id": entity.entity_id,  # NEW
                        "entity_name": entity.entity_name,  # NEW
                        "entity_type": entity.entity_type,  # NEW
                        "properties": entity.properties,  # NEW
                        "vector": entity_vectors[i],  # NEW
                    }  # NEW
                )  # NEW

            relationship_types = [r.relationship_type for r in normalized_graph.relationships]
            relationship_vectors = self.embedder.embed_chunks(relationship_types) if relationship_types else []

            for i, relationship in enumerate(normalized_graph.relationships):  # NEW
                relationship_payload.append(  # NEW
                    {  # NEW
                        "relationship_id": relationship.relationship_id,  # NEW
                        "source_entity": relationship.source_entity,  # NEW
                        "target_entity": relationship.target_entity,  # NEW
                        "relationship_type": relationship.relationship_type,  # NEW
                        "properties": relationship.properties,  # NEW
                        "vector": relationship_vectors[i],  # NEW
                    }  # NEW
                )  # NEW

        chunk_insert_result = self.milvus_client.insert_chunks(chunk_payload) if chunk_payload else {"inserted_count": 0}  # NEW
        entity_insert_result = self.milvus_client.insert_entities(entity_payload) if entity_payload else {"inserted_count": 0}  # NEW
        relationship_insert_result = self.milvus_client.insert_relationship(relationship_payload) if relationship_payload else {"inserted_count": 0}  # NEW

        return {
            "status": "ok",
            "normalized_graph": normalized_graph,
            "payload": chunk_payload,
            "inserted": {
                "chunks": chunk_insert_result,
                "entities": entity_insert_result,
                "relationships": relationship_insert_result,
            },
        }

    def search_chunks(self, query: str, limit: int = 10, filter_expr: str | None = None) -> list[dict[str, Any]]:
        """Search document chunks using semantic similarity."""
        query_embedding = self.embedder.embed_chunks([query])[0]
        if hasattr(self.milvus_client, "search_chunks"):
            try:
                return self.milvus_client.search_chunks(query_embedding, limit=limit, filter_expr=filter_expr)
            except TypeError:
                return self.milvus_client.search_chunks(query_embedding, limit=limit)
        return []

    def search_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Search entities using semantic similarity."""
        query_embedding = self.embedder.embed_chunks([query])[0]
        return self.milvus_client.search_entities(query_embedding, limit=limit)

    def hybrid_search(self, query: str, limit: int = 10) -> dict[str, Any]:
        """Perform hybrid search across chunks and entities."""
        chunks = self.search_chunks(query, limit=limit)
        entities = self.search_entities(query, limit=limit)
        return {
            "chunks": chunks,
            "entities": entities,
        }

    def traverse_graph(self, start_entities: list[str], max_hops: int = 2) -> dict[str, Any]:
        """Traverse knowledge graph starting from specific entities."""
        visited_entities = set()
        visited_relationships = []
        context_chunks = []
        current_entities = list(start_entities)

        for _ in range(max_hops):
            next_entities = []
            for entity_id in current_entities:
                if entity_id in visited_entities:
                    continue
                visited_entities.add(entity_id)

                # Fetch related chunks
                related_chunks = self.search_chunks(entity_id, limit=3)
                context_chunks.extend(related_chunks)

                # Fetch outgoing relationships
                outgoing = self.milvus_client.get_relationships_by_source(entity_id)
                for rel in outgoing:
                    visited_relationships.append(rel)
                    target = rel.get("target_entity")
                    if target and target not in visited_entities:
                        next_entities.append(target)

                # Fetch incoming relationships
                incoming = self.milvus_client.get_relationships_by_target(entity_id)
                for rel in incoming:
                    visited_relationships.append(rel)
                    source = rel.get("source_entity")
                    if source and source not in visited_entities:
                        next_entities.append(source)

            current_entities = list(set(next_entities))

        return {
            "visited_entities": list(visited_entities),
            "relationships": visited_relationships,
            "context_chunks": context_chunks,
            "total_hops": max_hops,
        }