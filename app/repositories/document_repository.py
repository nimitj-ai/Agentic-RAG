import logging
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import select, or_
from sqlalchemy.ext.asyncio import AsyncSession
from app.db.models import Document

logger = logging.getLogger(__name__)


class DocumentRepository:
    """Async repository for managing Document entities in PostgreSQL/SQLite."""

    @staticmethod
    async def create_document(
        session: AsyncSession,
        file_name: str,
        file_path: str,
        file_type: str,
        file_size: int,
        conversation_id: Optional[str] = None,
        ingestion_status: str = "pending",
    ) -> Document:
        """Create and persist a new Document record."""
        document = Document(
            file_name=file_name,
            file_path=file_path,
            file_type=file_type,
            file_size=file_size,
            conversation_id=conversation_id,
            ingestion_status=ingestion_status,
        )
        session.add(document)
        await session.flush()
        await session.refresh(document)
        logger.info(f"Created Document record: id={document.id}, name={file_name}, conversation_id={conversation_id}")
        return document

    @staticmethod
    async def get_document_by_id(
        session: AsyncSession,
        document_id: str,
    ) -> Optional[Document]:
        """Fetch a document by its primary key ID."""
        stmt = select(Document).where(Document.id == document_id)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    @staticmethod
    async def get_documents_by_conversation(
        session: AsyncSession,
        conversation_id: str,
    ) -> List[Document]:
        """Fetch all documents belonging to a specific conversation."""
        stmt = (
            select(Document)
            .where(Document.conversation_id == conversation_id)
            .order_by(Document.created_at.asc())
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def get_global_documents(
        session: AsyncSession,
    ) -> List[Document]:
        """Fetch all global knowledge base documents (conversation_id IS NULL)."""
        stmt = (
            select(Document)
            .where(Document.conversation_id.is_(None))
            .order_by(Document.created_at.asc())
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def get_documents_by_filenames(
        session: AsyncSession,
        file_names: List[str],
        conversation_id: Optional[str] = None,
    ) -> List[Document]:
        """Fetch documents matching a list of filenames within a conversation (or global)."""
        stmt = select(Document).where(Document.file_name.in_(file_names))
        if conversation_id:
            stmt = stmt.where(
                or_(
                    Document.conversation_id == conversation_id,
                    Document.conversation_id.is_(None),
                )
            )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    @staticmethod
    async def update_status(
        session: AsyncSession,
        document_id: str,
        status: str,
    ) -> Optional[Document]:
        """Update the ingestion status of a document."""
        document = await DocumentRepository.get_document_by_id(session, document_id)
        if document:
            document.ingestion_status = status
            document.updated_at = datetime.now(timezone.utc)
            await session.flush()
            logger.info(f"Updated status for document {document_id}: {status}")
        return document

    @staticmethod
    async def delete_document(
        session: AsyncSession,
        document_id: str,
    ) -> bool:
        """Delete a document record from DB."""
        document = await DocumentRepository.get_document_by_id(session, document_id)
        if document:
            await session.delete(document)
            await session.flush()
            logger.info(f"Deleted Document record: {document_id}")
            return True
        return False
