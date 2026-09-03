"""
CrewAI custom tools wrapping the Knowledge Graph retrieval methods
and re-ranker for use by CrewAI agents.
"""
import json
import logging
from typing import Any, Dict, List, Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Tool Input Schemas ──────────────────────────────────────────

class SearchInput(BaseModel):
    query: str = Field(description="The search query string.")
    top_k: int = Field(default=5, description="Number of results to return.")


class GraphTraversalInput(BaseModel):
    entity_names: str = Field(
        description="Comma-separated list of entity names to start traversal from."
    )
    max_hops: int = Field(default=2, description="Maximum number of hops in graph traversal.")


class RerankerInput(BaseModel):
    query: str = Field(description="The user query.")
    documents_json: str = Field(
        description="JSON string of a list of document dicts to re-rank."
    )
    top_k: int = Field(default=5, description="Number of top results to return.")


# ── Tool Implementations ──────────────────────────────────────

class VectorSearchTool(BaseTool):
    name: str = "vector_search"
    description: str = (
        "Search the knowledge base using semantic vector similarity. "
        "Best for general factual questions and summaries. "
        "Input: a search query string. Output: relevant document chunks."
    )
    args_schema: Type[BaseModel] = SearchInput

    kg: Any = None  # KnowledgeGraph instance, injected at creation

    def _run(self, query: str, top_k: int = 5) -> str:
        if self.kg is None:
            return "Error: Knowledge graph not initialized."
        try:
            results = self.kg.search_chunks(query, limit=top_k)
            # Normalize Milvus/PGVector results
            chunks = self._normalize_results(results)
            return json.dumps(chunks, indent=2)
        except Exception as e:
            logger.error(f"VectorSearchTool error: {e}")
            return f"Error during vector search: {e}"

    @staticmethod
    def _normalize_results(results) -> List[Dict]:
        """Normalize results from various vector store formats."""
        normalized = []
        if isinstance(results, list) and results and isinstance(results[0], list):
            results = results[0]
        for r in results:
            if hasattr(r, "entity"):
                data = r.entity
            elif isinstance(r, dict) and "entity" in r:
                data = r["entity"]
            elif isinstance(r, dict):
                data = r
            else:
                continue
            normalized.append({
                "content": data.get("chunk_text") or data.get("text", ""),
                "doc_id": data.get("document_id") or data.get("doc_id", "unknown"),
                "chunk_id": data.get("chunk_id", ""),
                "score": data.get("score", 0.0),
                "metadata": data.get("metadata", {}),
            })
        return normalized


class HybridSearchTool(BaseTool):
    name: str = "hybrid_search"
    description: str = (
        "Perform a hybrid search combining vector similarity over chunks "
        "AND entity matching. Best for queries mentioning specific financial "
        "terms, drugs, or conditions."
    )
    args_schema: Type[BaseModel] = SearchInput

    kg: Any = None

    def _run(self, query: str, top_k: int = 5) -> str:
        if self.kg is None:
            return "Error: Knowledge graph not initialized."
        try:
            hybrid_res = self.kg.hybrid_search(query, limit=top_k)
            output = {"chunks": [], "entities": []}

            # Process chunks
            raw_chunks = hybrid_res.get("chunks", [])
            if raw_chunks and isinstance(raw_chunks[0], list):
                raw_chunks = raw_chunks[0]
            for r in raw_chunks:
                data = r.entity if hasattr(r, "entity") else (r.get("entity", r) if isinstance(r, dict) else {})
                if isinstance(data, dict):
                    output["chunks"].append({
                        "content": data.get("chunk_text") or data.get("text", ""),
                        "doc_id": data.get("document_id", "unknown"),
                        "chunk_id": data.get("chunk_id", ""),
                    })

            # Process entities
            raw_entities = hybrid_res.get("entities", [])
            if raw_entities and isinstance(raw_entities[0], list):
                raw_entities = raw_entities[0]
            for e in raw_entities:
                data = e.entity if hasattr(e, "entity") else (e.get("entity", e) if isinstance(e, dict) else {})
                if isinstance(data, dict):
                    output["entities"].append({
                        "entity_name": data.get("entity_name", ""),
                        "entity_type": data.get("entity_type", ""),
                    })

            return json.dumps(output, indent=2)
        except Exception as e:
            logger.error(f"HybridSearchTool error: {e}")
            return f"Error during hybrid search: {e}"


class GraphTraversalTool(BaseTool):
    name: str = "graph_traversal"
    description: str = (
        "Traverse the knowledge graph starting from specific entities to find "
        "connected relationships and related information. Best for complex "
        "multi-hop financial reasoning (e.g., subsidiary -> parent -> revenue -> "
        "contraindication)."
    )
    args_schema: Type[BaseModel] = GraphTraversalInput

    kg: Any = None

    def _run(self, entity_names: str, max_hops: int = 2) -> str:
        if self.kg is None:
            return "Error: Knowledge graph not initialized."
        try:
            names = [n.strip() for n in entity_names.split(",") if n.strip()]
            if not names:
                return "Error: No entity names provided."

            traversal = self.kg.traverse_graph(names, max_hops=max_hops)
            output = {
                "visited_entities": traversal.get("visited_entities", []),
                "relationships": [],
                "context_chunks": [],
            }

            for rel in traversal.get("relationships", []):
                data = rel if isinstance(rel, dict) else (rel.entity if hasattr(rel, "entity") else {})
                output["relationships"].append({
                    "source": data.get("source_entity", ""),
                    "target": data.get("target_entity", ""),
                    "type": data.get("relationship_type", ""),
                })

            for chunk in traversal.get("context_chunks", []):
                data = chunk if isinstance(chunk, dict) else (chunk.entity if hasattr(chunk, "entity") else {})
                if isinstance(data, dict):
                    text = data.get("chunk_text") or data.get("text", "")
                    if text:
                        output["context_chunks"].append(text[:500])

            return json.dumps(output, indent=2)
        except Exception as e:
            logger.error(f"GraphTraversalTool error: {e}")
            return f"Error during graph traversal: {e}"


class RerankerTool(BaseTool):
    name: str = "rerank_results"
    description: str = (
        "Re-rank a list of retrieved documents using a cross-encoder model "
        "to improve relevance ordering. Input documents as a JSON string."
    )
    args_schema: Type[BaseModel] = RerankerInput

    reranker: Any = None

    def _run(self, query: str, documents_json: str, top_k: int = 5) -> str:
        try:
            documents = json.loads(documents_json)
            if self.reranker is None:
                from app.rag.reranker import CrossEncoderReranker
                self.reranker = CrossEncoderReranker()

            reranked = self.reranker.rerank(query, documents, top_k=top_k)
            return json.dumps(reranked, indent=2)
        except Exception as e:
            logger.error(f"RerankerTool error: {e}")
            return f"Error during re-ranking: {e}"
