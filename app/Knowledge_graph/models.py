from dataclasses import dataclass
from typing import Any, List
from pydantic import BaseModel,Field

class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    chunk_text: str
    embedding: List[float]
    metadata: dict[str, Any]

class Entity(BaseModel):
    """
    Represents one entity extracted from a document.
    """

    entity_id: str
    entity_name: str
    entity_type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class Relationship(BaseModel):
    """
    Represents a relationship between two entities.
    """

    relationship_id: str
    source_entity: str
    target_entity: str
    relationship_type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class ExtractedGraph(BaseModel):
    """
    Output returned by the LLM.
    """

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)  