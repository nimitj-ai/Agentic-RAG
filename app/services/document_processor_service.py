from pathlib import Path
from typing import Any, Dict

from app.Knowledge_graph.graph import KnowledgeGraph
from app.rag.chunker_ import Chunker
from app.rag.embedder import DocumentEmbedder
from app.rag.parser_ import DocumentParser
from app.workflow.ingestion_graph import ingestion_graph


class IngestionService:
    # NEW
    def __init__(self, chunk_size: int = 1200, chunk_overlap: int = 250):
        self.parser = DocumentParser()
        self.chunker = Chunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = DocumentEmbedder()
        self.knowledge_graph = KnowledgeGraph()
        self.graph = ingestion_graph

    # UPDATED
    def process_document(self, document_id: str, file_path: Path) -> Dict[str, Any]:
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        initial_state = {
            "document_id": document_id,
            "file_path": str(file_path),
            "text": "",
            "chunks": [],
            "embeddings": [],
            "extracted_graph": None,
            "normalized_graph": None,
            "results": {}
        }
        
        try:
            final_state = self.graph.invoke(initial_state)
            return {
                "document_id": document_id,
                "total_chunks": len(final_state.get("chunks", [])),
                "payload": final_state.get("results", {}).get("payload", []),
                "message": "Document ingested successfully.",
            }
        except Exception as exc:
            return {
                "document_id": document_id,
                "total_chunks": 0,
                "message": str(exc),
            }