import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import String, Text, DateTime, ForeignKey, JSON, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.db.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Conversation(Base):
    """ORM model representing a chat conversation session."""
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    user_id: Mapped[str] = mapped_column(
        String(100), default="default_user", index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(
        String(255), default="New Conversation", nullable=False
    )
    summary: Mapped[Optional[dict]] = mapped_column(
        JSON, nullable=True, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    # Relationship to messages (Cascades deletion of messages when conversation is deleted)
    messages: Mapped[List["Message"]] = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.timestamp.asc()",
    )

    documents: Mapped[List["Document"]] = relationship(
        "Document",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Document.created_at.asc()",
    )


class Message(Base):
    """ORM model representing an individual message in a conversation."""
    __tablename__ = "messages"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    role: Mapped[str] = mapped_column(
        String(20), nullable=False
    )  # "user", "assistant", "system"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )

    # Relationship back to conversation
    conversation: Mapped["Conversation"] = relationship(
        "Conversation", back_populates="messages"
    )

class Document(Base):
    """ORM model representing a document uploaded by a user."""
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    conversation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        index=True,
        nullable=True,
    )
    file_name: Mapped[str] = mapped_column(
        String(255), nullable=False,index=True
        )
    file_path: Mapped[str] = mapped_column(
        String(500), nullable=False
        )
    file_type: Mapped[str] = mapped_column(
        String(50), nullable=False
        )
    file_size: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
        )
    ingestion_status: Mapped[str] = mapped_column(
        String(30), nullable=False, default="pending",index=True
        )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    # Relationship back to conversation
    conversation: Mapped[Optional["Conversation"]]= relationship(
        "Conversation", back_populates="documents"
    )

    @property
    def filename(self) -> str:
        """Property alias for file_name for backward compatibility."""
        return self.file_name
