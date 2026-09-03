from fastapi import APIRouter, File, UploadFile, BackgroundTasks, HTTPException, Depends, status
from typing import Any, Dict, List, Optional
from pathlib import Path
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.infrastructure.storage.local_storage import LocalStorage
from app.services.file_upload_service import FileUploadService
from app.services.document_processor_service import IngestionService
from app.services.conversation_document_service import ConversationDocumentService
from app.schemas.documents import ProcessedDocumentResponse
from app.ingestion.job_manager import ingestion_job_manager, JobStatus

router = APIRouter(prefix="/documents", tags=["Documents"])
storage_engine = LocalStorage()
upload_service = FileUploadService(storage=storage_engine)
processor_service = IngestionService()
conv_doc_service = ConversationDocumentService(ingestion_service=processor_service)


def run_background_ingestion(job_id: str, doc_id: str, file_path: Path):
    ingestion_job_manager.update_job_status(
        job_id,
        JobStatus.PROCESSING,
        stage="Parsing document & extracting text content...",
        progress=25,
    )
    try:
        ingestion_job_manager.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage="Generating dense vector embeddings & extracting entities...",
            progress=65,
        )
        result = processor_service.process_document(doc_id, file_path)
        ingestion_job_manager.update_job_status(
            job_id,
            JobStatus.COMPLETED,
            stage="Document processed successfully & indexed in Knowledge Graph.",
            progress=100,
            result=result,
        )
    except Exception as e:
        ingestion_job_manager.update_job_status(
            job_id,
            JobStatus.FAILED,
            stage="Processing failed",
            progress=100,
            error=str(e),
        )


@router.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
async def ingest_files(background_tasks: BackgroundTasks, files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Submit multiple documents for asynchronous ingestion pipeline processing."""
    jobs = []
    for file in files:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)

        result = upload_service.upload(file)
        doc_id = result["document_id"]
        saved_file_path = Path(result["file_path"])

        if not saved_file_path.exists():
            fallback_path = (storage_engine.storage_dir / result["filename"]).resolve()
            if fallback_path.exists():
                saved_file_path = fallback_path

        job = ingestion_job_manager.create_job(result["filename"], file_size=file_size)
        background_tasks.add_task(run_background_ingestion, job.job_id, doc_id, saved_file_path)
        jobs.append({
            "job_id": job.job_id,
            "document_id": doc_id,
            "filename": result["filename"],
            "file_size": file_size,
            "status": job.status,
            "stage": job.stage,
            "progress": job.progress,
        })

    return {
        "jobs": jobs,
        "message": f"{len(jobs)} document(s) submitted for ingestion",
    }


@router.get("/jobs/{job_id}")
async def get_job_status(job_id: str) -> Dict[str, Any]:
    job = ingestion_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "file_size": job.file_size,
        "status": job.status,
        "stage": job.stage,
        "progress": job.progress,
        "result": job.result,
        "error": job.error,
        "warning": job.warning,
    }



@router.post("/upload", response_model=ProcessedDocumentResponse)
async def upload_file(file: UploadFile = File(...)):
    result = upload_service.upload(file)
    doc_id = result["document_id"]
    saved_file_path = Path(result["file_path"])

    if not saved_file_path.exists():
        fallback_path = (storage_engine.storage_dir / result["filename"]).resolve()
        if fallback_path.exists():
            saved_file_path = fallback_path

    processing_result = processor_service.process_document(doc_id, saved_file_path)

    return ProcessedDocumentResponse(
        document_id=doc_id,
        total_chunks=processing_result.get("total_chunks", 0),
        message="File uploaded, parsed, chunked, and embedded successfully!"
    )


# --- CONVERSATION-CENTRIC ENDPOINTS ---

@router.post("/conversations/{conversation_id}/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_conversation_document(
    conversation_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Upload a document attached to a specific conversation."""
    content = await file.read()
    doc = await conv_doc_service.register_and_save_upload(
        session=db,
        file_bytes=content,
        file_name=file.filename,
        file_type=file.content_type or "application/octet-stream",
        conversation_id=conversation_id,
    )
    await db.commit()

    # Trigger background indexing
    background_tasks.add_task(conv_doc_service.process_document_indexing, db, doc.id)

    return {
        "id": doc.id,
        "filename": doc.file_name,
        "status": doc.ingestion_status,
        "conversation_id": conversation_id,
        "file_size": doc.file_size,
    }


@router.get("/conversations/{conversation_id}")
async def list_conversation_documents(
    conversation_id: str,
    db: AsyncSession = Depends(get_db),
) -> List[Dict[str, Any]]:
    """List all documents belonging to a conversation."""
    docs = await conv_doc_service.get_conversation_documents(db, conversation_id)
    return [
        {
            "id": doc.id,
            "filename": doc.file_name,
            "status": doc.ingestion_status,
            "file_size": doc.file_size,
            "created_at": doc.created_at.isoformat() if doc.created_at else None,
        }
        for doc in docs
    ]


@router.delete("/{document_id}")
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Delete a document by ID."""
    success = await conv_doc_service.delete_document(db, document_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {document_id} deleted successfully", "deleted": True}