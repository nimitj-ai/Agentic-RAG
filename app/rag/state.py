from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class RAGState(BaseModel):
    """State object passed through the RAG LangGraph execution pipeline."""

    question: str
    session_id: str = "default"
    chat_history: List[Dict[str, Any]] = Field(default_factory=list)
    conv_summary: Dict[str, Any] = Field(default_factory=dict)
    retrieval_strategy: Literal["vector", "hybrid", "graph_traversal"] = "vector"
    llm_choice: str = "ollama"
    context: List[Dict[str, Any]] = Field(default_factory=list)
    # Rich citation objects: {"doc_id", "doc_name", "page_number", "chunk_id", "relevance_score"}
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    final_answer: str = ""
    error: Optional[str] = None
