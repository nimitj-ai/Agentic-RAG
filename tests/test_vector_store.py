from app.infrastructure.vector_store.base import VectorStore
from app.infrastructure.vector_store.milvus_client import MilvusClient


class FakeVectorStore(VectorStore):
    def __init__(self):
        self.calls = []

    def connect(self, **kwargs):
        self.calls.append(("connect", kwargs))
        return True

    def disconnect(self):
        self.calls.append(("disconnect", {}))

    def has_collection(self, collection_name: str) -> bool:
        self.calls.append(("has_collection", collection_name))
        return False

    def create_collection(self, collection_name: str, schema: dict) -> bool:
        self.calls.append(("create_collection", collection_name, schema))
        return True

    def create_index(self, collection_name: str, field_name: str, index_type: str = "HNSW", metric_type: str = "COSINE") -> bool:
        self.calls.append(("create_index", collection_name, field_name, index_type, metric_type))
        return True

    def load_collection(self, collection_name: str) -> bool:
        self.calls.append(("load_collection", collection_name))
        return True

    def insert(self, collection_name: str, data: list[dict]) -> int:
        self.calls.append(("insert", collection_name, data))
        return len(data)

    def search(self, collection_name: str, data: list[float], limit: int = 5) -> list[dict]:
        self.calls.append(("search", collection_name, data, limit))
        return []

    def query(self, collection_name: str, filter: dict | None = None, output_fields: list[str] | None = None) -> list[dict]:
        self.calls.append(("query", collection_name, filter, output_fields))
        return []

    def flush(self, collection_name: str | None = None) -> bool:
        self.calls.append(("flush", collection_name))
        return True


def test_milvus_client_insert_chunks_delegates_to_vector_store():
    fake_store = FakeVectorStore()
    client = MilvusClient(vector_store=fake_store)

    result = client.insert_chunks([
        {
            "chunk_id": "chunk-1",
            "document_id": "doc-1",
            "chunk_text": "hello world",
            "embedding": [0.1, 0.2],
            "metadata": {"source": "test"},
        }
    ])

    assert result["inserted_count"] == 1
    assert fake_store.calls[-1][0] == "insert"
