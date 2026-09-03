import os
import shutil
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.repositories.document_repository import DocumentRepository
from app.services.document_processor_service import IngestionService

logger = logging.getLogger(__name__)

# Base upload directory inside app/uploads/conversations
UPLOAD_BASE_DIR = Path("app/uploads/conversations")


class ConversationDocumentService:
    """Service orchestrating conversation-centric document lifecycle & ingestion."""

    def __init__(self, ingestion_service: Optional[IngestionService] = None):
        self.ingestion_service = ingestion_service or IngestionService()

    async def register_and_save_upload(
        self,
        session: AsyncSession,
        file_bytes: bytes,
        file_name: str,
        file_type: str,
        conversation_id: Optional[str] = None,
    ) -> Document:
        """Saves file to disk and creates an initial DB record with 'pending' status."""
        # 1. Create DB record
        doc = await DocumentRepository.create_document(
            session=session,
            file_name=file_name,
            file_path="",  # temporary placeholder
            file_type=file_type,
            file_size=len(file_bytes),
            conversation_id=conversation_id,
            ingestion_status="pending",
        )

        # 2. Setup directory path: app/uploads/conversations/<conv_id or global>/
        target_dir = UPLOAD_BASE_DIR / (conversation_id or "global")
        target_dir.mkdir(parents=True, exist_ok=True)  # Auto-creates missing subdirectories
        safe_path = target_dir / f"{doc.id}_{file_name}"

        # 3. Write file to disk
        with open(safe_path, "wb") as f:
            f.write(file_bytes)

        # 4. Update file_path in DB
        doc.file_path = str(safe_path)
        await session.flush()

        logger.info(f"Registered document {doc.id} ({file_name}) for conversation {conversation_id}")
        return doc

    async def process_document_indexing(
        self,
        session: AsyncSession,
        document_id: str,
    ) -> Dict[str, Any]:
        """Runs the ingestion pipeline for a registered document and updates DB status."""
        doc = await DocumentRepository.get_document_by_id(session, document_id)
        if not doc:
            raise ValueError(f"Document {document_id} not found")

        # Update status to indexing
        await DocumentRepository.update_status(session, document_id, "indexing")
        await session.commit()

        try:
            file_path = Path(doc.file_path)
            # Pass document and metadata to ingestion service
            result = self.ingestion_service.process_document(
                document_id=doc.id,
                file_path=file_path,
            )

            # Update status based on ingestion outcome
            status = "completed" if result.get("total_chunks", 0) > 0 else "failed"
            await DocumentRepository.update_status(session, document_id, status)
            await session.commit()

            logger.info(f"Indexing completed for doc {document_id}: status={status}")
            return result
        except Exception as exc:
            logger.error(f"Indexing failed for doc {document_id}: {exc}", exc_info=True)
            await DocumentRepository.update_status(session, document_id, "failed")
            await session.commit()
            raise exc

    async def get_conversation_documents(
        self,
        session: AsyncSession,
        conversation_id: str,
    ) -> List[Document]:
        """Retrieves all documents associated with a specific conversation."""
        return await DocumentRepository.get_documents_by_conversation(session, conversation_id)

    async def get_global_documents(
        self,
        session: AsyncSession,
    ) -> List[Document]:
        """Retrieves all global documents."""
        return await DocumentRepository.get_global_documents(session)

    async def delete_document(
        self,
        session: AsyncSession,
        document_id: str,
    ) -> bool:
        """Deletes a document record from DB and deletes its physical file from disk."""
        doc = await DocumentRepository.get_document_by_id(session, document_id)
        if not doc:
            return False

        # Remove physical file if it exists
        if doc.file_path and os.path.exists(doc.file_path):
            try:
                os.remove(doc.file_path)
            except OSError as e:
                logger.warning(f"Could not delete physical file {doc.file_path}: {e}")

        # Delete DB record
        deleted = await DocumentRepository.delete_document(session, document_id)
        await session.commit()
        return deleted
