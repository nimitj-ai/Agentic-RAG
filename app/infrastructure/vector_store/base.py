from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class VectorStore(ABC):
    """Abstract interface for vector-store backends."""

    @abstractmethod
    def connect(self, **kwargs: Any) -> bool:
        """Initialize the connection to the backend."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close any open backend connection."""

    @abstractmethod
    def has_collection(self, collection_name: str) -> bool:
        """Return whether a collection already exists."""

    @abstractmethod
    def create_collection(self, collection_name: str, schema: dict[str, Any]) -> bool:
        """Create a collection with the provided schema."""

    @abstractmethod
    def create_index(self, collection_name: str, field_name: str, index_type: str = "HNSW", metric_type: str = "COSINE") -> bool:
        """Create an index for the given field."""

    @abstractmethod
    def load_collection(self, collection_name: str) -> bool:
        """Load a collection into memory for queries."""

    @abstractmethod
    def insert(self, collection_name: str, data: list[dict[str, Any]]) -> int:
        """Insert rows into a collection."""

    @abstractmethod
    def search(self, collection_name: str, data: list[float], limit: int = 5) -> list[dict[str, Any]]:
        """Search for similar vectors."""

    @abstractmethod
    def query(self, collection_name: str, filter: dict[str, Any] | None = None, output_fields: list[str] | None = None) -> list[dict[str, Any]]:
        """Query rows using a filter."""

    @abstractmethod
    def flush(self, collection_name: str | None = None) -> bool:
        """Flush pending writes for a collection or the backend."""
