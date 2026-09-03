import asyncio
from pathlib import Path

from app.api.routes import documents as documents_route
from app.rag.chunker_ import Chunker
from app.schemas.documents import TextChunk
from app.services.document_processor_service import IngestionService


class DummyUploadFile:
    filename = "test.pdf"


def test_upload_file_uses_uploaded_file_path(monkeypatch, tmp_path):
    captured = {}

    def fake_upload(file):
        return {
            "document_id": "doc-123",
            "filename": "test.pdf",
            "file_path": str(tmp_path / "test.pdf"),
            "message": "ok",
        }

    def fake_process_document(document_id, file_path):
        captured["document_id"] = document_id
        captured["file_path"] = file_path
        return {"total_chunks": 1}

    monkeypatch.setattr(documents_route.upload_service, "upload", fake_upload)
    monkeypatch.setattr(documents_route.processor_service, "process_document", fake_process_document)

    async def run_upload():
        return await documents_route.upload_file(file=DummyUploadFile())

    result = asyncio.run(run_upload())

    assert result.document_id == "doc-123"
    assert captured["document_id"] == "doc-123"
    assert captured["file_path"] == Path(tmp_path / "test.pdf")


def test_chunker_creates_text_chunks_with_expected_fields():
    chunker = Chunker(chunk_size=10, chunk_overlap=0)

    chunks = chunker.split_text("one two three four five six", "doc-123")

    assert len(chunks) == 1
    assert chunks[0].chunk_id
    assert chunks[0].document_id == "doc-123"
    assert chunks[0].text == "one two three four five six"


def test_process_document_returns_actual_chunk_count(monkeypatch, tmp_path):
    service = IngestionService(chunk_size=10, chunk_overlap=0)
    input_file = tmp_path / "sample.txt"
    input_file.write_text("one two three four", encoding="utf-8")

    monkeypatch.setattr(service.parser, "parse", lambda _: "one two three four")
    monkeypatch.setattr(
        service.chunker,
        "split_text",
        lambda text, document_id: [
            TextChunk(
                chunk_id="chunk-1",
                document_id=document_id,
                text=text,
                metadata={"word_count": 4},
            )
        ],
    )
    monkeypatch.setattr(service.embedder, "embed_chunks", lambda texts: [[0.1] * service.embedder.embedding_dim for _ in texts])
    monkeypatch.setattr(service.knowledge_graph, "ingest_document", lambda records: {"status": "ok"})

    result = service.process_document("doc-123", input_file)

    assert result["document_id"] == "doc-123"
    assert result["total_chunks"] == 1
    assert result["payload"][0]["chunk_id"] == "chunk-1"
