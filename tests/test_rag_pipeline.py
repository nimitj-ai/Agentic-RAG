import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.Knowledge_graph.graph import KnowledgeGraph
from app.Knowledge_graph.models import Entity, Relationship, ExtractedGraph
from app.rag.service import RAGAgent

client = TestClient(app)

def test_knowledge_graph_ingestion_and_search():
    kg = KnowledgeGraph()
    extracted_graph = ExtractedGraph(
        entities=[
            Entity(entity_id="Maca", entity_name="Maca", entity_type="Ingredient"),
            Entity(entity_id="Fatigue", entity_name="Fatigue", entity_type="Symptom"),
        ],
        relationships=[
            Relationship(
                relationship_id="rel_1",
                source_entity="Maca",
                target_entity="Fatigue",
                relationship_type="ALLEVIATES_SYMPTOM",
            )
        ]
    )
    chunks = [
        {"chunk_id": "c1", "document_id": "doc1", "chunk_text": "Maca is an adaptogen ingredient that alleviates fatigue in women."}
    ]

    res = kg.ingest_document(graph=extracted_graph, chunks=chunks)
    assert res["status"] == "ok"

    # Search chunks
    chunk_results = kg.search_chunks("What helps with fatigue?", limit=3)
    assert len(chunk_results) > 0

    # Search entities
    entity_results = kg.search_entities("Maca", limit=3)
    assert len(entity_results) > 0

    # Hybrid search
    hybrid_res = kg.hybrid_search("Maca and fatigue", limit=3)
    assert "chunks" in hybrid_res
    assert "entities" in hybrid_res

    # Graph traversal
    traversal = kg.traverse_graph(["Maca"], max_hops=2)
    assert "visited_entities" in traversal
    assert "relationships" in traversal


def test_rag_agent_query_execution():
    agent = RAGAgent()
    res = agent.process_query("What does Maca do for women?")
    assert res["success"] is True
    assert "answer" in res
    assert "retrieval_strategy" in res


def test_async_ingest_and_chat_endpoints(tmp_path):
    dummy_file = tmp_path / "sample.txt"
    dummy_file.write_text("Maca root helps alleviate fatigue and improves energy in women.")

    # Test /documents/ingest 202 Accepted
    with open(dummy_file, "rb") as f:
        response = client.post("/api/v1/documents/ingest", files={"file": ("sample.txt", f, "text/plain")})
    assert response.status_code == 202
    data = response.json()
    assert "job_id" in data
    job_id = data["job_id"]

    # Check job status
    job_resp = client.get(f"/api/v1/documents/jobs/{job_id}")
    assert job_resp.status_code == 200

    # Test /chat non-streaming
    chat_resp = client.post("/api/v1/chat", json={"question": "What is Maca?", "stream": False})
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["success"] is True

    # Test /chat streaming
    stream_resp = client.post("/api/v1/chat", json={"question": "What is Maca?", "stream": True})
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
