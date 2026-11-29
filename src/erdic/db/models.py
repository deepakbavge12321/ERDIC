from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from erdic.core.config import EMBEDDING_DIMENSIONS


class Base(DeclarativeBase):
    pass


class Record:
    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    meta: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict, server_default=text("'{}'::jsonb"))


class Document(Record, Base):
    __tablename__ = "documents"
    title: Mapped[str] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True)
    storage_key: Mapped[str] = mapped_column(Text)
    media_type: Mapped[str] = mapped_column(String(50))
    byte_size: Mapped[int]
    page_count: Mapped[int | None]
    status: Mapped[str] = mapped_column(String(12), default="PENDING", index=True)
    embedding_provider: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (Index("ix_documents_metadata", "metadata", postgresql_using="gin"),)


class DocumentChunk(Record, Base):
    __tablename__ = "document_chunks"
    document_id: Mapped[UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    position: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    page_number: Mapped[int | None]
    section: Mapped[str | None] = mapped_column(Text)
    token_count: Mapped[int]
    start_char: Mapped[int]
    end_char: Mapped[int]
    lexeme_count: Mapped[int | None]
    embedding: Mapped[Any | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS), deferred=True)
    __table_args__ = (
        UniqueConstraint("document_id", "position"),
        Index("ix_document_chunks_metadata", "metadata", postgresql_using="gin"),
        Index("ix_document_chunks_english", text("to_tsvector('english', content)"), postgresql_using="gin"),
        Index("ix_document_chunks_embedding_hnsw", "embedding", postgresql_using="hnsw",
              postgresql_ops={"embedding": "vector_cosine_ops"}),
    )


class ChunkTerm(Record, Base):
    __tablename__ = "chunk_terms"
    chunk_id: Mapped[UUID] = mapped_column(ForeignKey("document_chunks.id", ondelete="CASCADE"))
    term: Mapped[str] = mapped_column(Text, index=True)
    term_frequency: Mapped[int]
    __table_args__ = (UniqueConstraint("chunk_id", "term"),)


class Query(Record, Base):
    __tablename__ = "queries"
    question: Mapped[str] = mapped_column(Text)
    filters: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    subqueries: Mapped[list[str]] = mapped_column(JSONB, default=list)


class RetrievalResult(Record, Base):
    __tablename__ = "retrieval_results"
    query_id: Mapped[UUID] = mapped_column(ForeignKey("queries.id", ondelete="CASCADE"), index=True)
    chunk_id: Mapped[UUID | None] = mapped_column(ForeignKey("document_chunks.id", ondelete="SET NULL"), index=True)
    document_title: Mapped[str] = mapped_column(Text)
    rank: Mapped[int]
    strategy: Mapped[str] = mapped_column(String(12))
    score: Mapped[float] = mapped_column(Float)
    scores: Mapped[dict[str, float]] = mapped_column(JSONB)
    ranks: Mapped[dict[str, int]] = mapped_column(JSONB)


class Answer(Record, Base):
    __tablename__ = "answers"
    query_id: Mapped[UUID] = mapped_column(ForeignKey("queries.id", ondelete="CASCADE"), index=True)
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    confidence: Mapped[float] = mapped_column(Float)
    token_usage: Mapped[dict[str, int]] = mapped_column(JSONB)


class Evaluation(Record, Base):
    __tablename__ = "evaluations"
    query_id: Mapped[UUID] = mapped_column(ForeignKey("queries.id", ondelete="CASCADE"), index=True)
    answer_id: Mapped[UUID | None] = mapped_column(ForeignKey("answers.id", ondelete="CASCADE"), index=True)
    metric: Mapped[str] = mapped_column(Text)
    value: Mapped[float | None] = mapped_column(Float)
    reason: Mapped[str | None] = mapped_column(Text)
