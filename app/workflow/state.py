from typing import Any, Dict, List, TypedDict
from app.Knowledge_graph.models import ExtractedGraph


class IngestionState(TypedDict):
    document_id: str
    file_path: str
    text: str
    chunks: List[Any]
    embeddings: List[List[float]]
    extracted_graph: ExtractedGraph | None
    normalized_graph: ExtractedGraph | None
    results: Dict[str, Any]
