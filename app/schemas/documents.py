from typing import Any, Dict

from pydantic_settings import BaseSettings


class UploadResponse(BaseSettings):
    document_id: str
    filename: str
    message: str
    metadata: Dict[str, Any] = {}

class ProcessedDocumentResponse(BaseSettings):
    document_id: str
    total_chunks: int
    message: str

class TextChunk(BaseSettings):
    chunk_id: str
    document_id: str
    text: str
    metadata: Dict[str, Any] = {}
