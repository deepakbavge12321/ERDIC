from typing import Any, Generic, TypeVar
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from erdic.core.config import MAX_PAGE_SIZE
from erdic.core.errors import ErdicError
from erdic.db.models import (
    Answer,
    ChunkTerm,
    Document,
    DocumentChunk,
    Evaluation,
    Query,
    Record,
    RetrievalResult,
)

T = TypeVar("T", bound=Record)


class BaseRepository(Generic[T]):
    model: type[T]

    def __init__(self, session: Session) -> None:
        self.session = session

    def get(self, id: UUID, *, lock: bool = False) -> T | None:
        return self.session.get(self.model, id, with_for_update=lock)

    def get_or_raise(self, id: UUID, *, lock: bool = False) -> T:
        obj = self.get(id, lock=lock)
        if obj is None:
            raise ErdicError("not_found", f"{self.model.__name__} missing", 404, {"id": str(id)})
        return obj

    def list(self, *filters: ColumnElement[bool], limit: int = 100, offset: int = 0) -> list[T]:
        if not 1 <= limit <= MAX_PAGE_SIZE or offset < 0:
            raise ErdicError("invalid_pagination", "invalid limit or offset", 422)
        statement = select(self.model).where(*filters).order_by(self.model.created_at, self.model.id)
        return list(self.session.scalars(statement.limit(limit).offset(offset)))

    def count(self, *filters: ColumnElement[bool]) -> int:
        return self.session.scalar(select(func.count()).select_from(self.model).where(*filters)) or 0

    def add(self, obj: T) -> T:
        self.session.add(obj)
        self.session.flush()
        return obj

    def create(self, **values: Any) -> T:
        return self.add(self.model(**values))

    def delete(self, obj: T) -> None:
        self.session.delete(obj)
        self.session.flush()


class DocumentRepository(BaseRepository[Document]):
    model = Document

    def by_hash(self, content_hash: str) -> Document | None:
        return self.session.scalar(select(Document).where(Document.content_hash == content_hash))


class DocumentChunkRepository(BaseRepository[DocumentChunk]):
    model = DocumentChunk

    def for_document(self, document_id: UUID, *, limit: int | None = None, offset: int = 0) -> list[DocumentChunk]:
        query = select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        query = query.order_by(DocumentChunk.position).offset(offset).limit(limit)
        return list(self.session.scalars(query))

    def create_many(self, chunks: list[dict[str, Any]]) -> list[DocumentChunk]:
        rows = [DocumentChunk(**chunk) for chunk in chunks]
        self.session.add_all(rows)
        self.session.flush()
        return rows

    def delete_for_document(self, document_id: UUID) -> None:
        self.session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document_id))

    def embedded_count(self, document_id: UUID) -> int:
        return self.count(DocumentChunk.document_id == document_id, DocumentChunk.embedding.is_not(None))

    def count_for_document(self, document_id: UUID) -> int:
        return self.count(DocumentChunk.document_id == document_id)

    def missing_embeddings(self, document_id: UUID) -> list[DocumentChunk]:
        query = select(DocumentChunk).where(
            DocumentChunk.document_id == document_id, DocumentChunk.embedding.is_(None)
        ).order_by(DocumentChunk.position)
        return list(self.session.scalars(query))

    def known_embeddings(self, content: list[str], provider: str, exclude: UUID | None) -> dict[str, list[float]]:
        query = (
            select(DocumentChunk.content, DocumentChunk.embedding).join(Document)
            .where(Document.embedding_provider == provider, DocumentChunk.embedding.is_not(None),
                   DocumentChunk.content.in_(content))
            .distinct(DocumentChunk.content).order_by(DocumentChunk.content, DocumentChunk.id)
        )
        if exclude is not None:
            query = query.where(Document.id != exclude)
        return {text: [float(value) for value in vector] for text, vector in self.session.execute(query)}

    def set_embedding(self, chunk: DocumentChunk, vector: list[float]) -> None:
        from erdic.core.config import EMBEDDING_DIMENSIONS

        if len(vector) != EMBEDDING_DIMENSIONS:
            raise ValueError(f"expected an embedding of width {EMBEDDING_DIMENSIONS}, got {len(vector)}")
        chunk.embedding = vector


class ChunkTermRepository(BaseRepository[ChunkTerm]):
    model = ChunkTerm


class QueryRepository(BaseRepository[Query]):
    model = Query


class RetrievalResultRepository(BaseRepository[RetrievalResult]):
    model = RetrievalResult


class AnswerRepository(BaseRepository[Answer]):
    model = Answer


class EvaluationRepository(BaseRepository[Evaluation]):
    model = Evaluation
