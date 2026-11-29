from typing import Any
from uuid import uuid4

from sqlalchemy import Connection, Select, func, select, text
from sqlalchemy.orm import Session

from erdic.db.models import ChunkTerm, Document, DocumentChunk
from erdic.schemas.research import SearchFilters


def filtered_chunks(filters: SearchFilters) -> Select[Any]:
    criteria: list[Any] = []
    if filters.document_ids is not None:
        criteria.append(Document.id.in_(filters.document_ids))
    if filters.statuses is not None:
        criteria.append(Document.status.in_(filters.statuses))
    if filters.document_metadata:
        criteria.append(Document.meta.contains(filters.document_metadata))
    if filters.chunk_metadata:
        criteria.append(DocumentChunk.meta.contains(filters.chunk_metadata))
    if filters.page_number is not None:
        criteria.append(DocumentChunk.page_number == filters.page_number)
    return select(DocumentChunk, Document).join(Document, Document.id == DocumentChunk.document_id).where(*criteria)


def dense_rows(
    session: Session, filters: SearchFilters, vector: list[float], limit: int,
    min_similarity: float | None, ef_search: int, identity: str,
) -> list[Any]:
    distance = DocumentChunk.embedding.cosine_distance(vector)
    query = filtered_chunks(filters).add_columns(distance.label("distance"))
    query = query.where(DocumentChunk.embedding.is_not(None), Document.embedding_provider == identity)
    session.execute(text("SELECT set_config('hnsw.ef_search', :size, true)"), {"size": str(ef_search)})
    ranked = session.execute(query.order_by(distance).limit(limit))
    candidates = [(chunk, doc, float(value)) for chunk, doc, value in ranked if value is not None]
    return [
        (chunk, doc, value)
        for chunk, doc, value in sorted(candidates, key=lambda row: (row[2], row[1].title, row[0].position, row[0].id))
        if min_similarity is None or 1.0 - value >= min_similarity
    ]


def bm25_rows(
    session: Session, filters: SearchFilters, question: str, limit: int, k1: float, b: float,
) -> list[Any]:
    terms = select(func.unnest(func.tsvector_to_array(func.to_tsvector("english", question))).label("term")).cte()
    matches = (
        select(ChunkTerm.chunk_id, ChunkTerm.term, ChunkTerm.term_frequency)
        .join(terms, terms.c.term == ChunkTerm.term).cte()
    )
    counts = select(matches.c.term, func.count().label("df")).group_by(matches.c.term).cte()
    stats = select(func.count().label("n"), func.avg(DocumentChunk.lexeme_count).label("avgdl")).where(
        DocumentChunk.lexeme_count.is_not(None)
    ).cte()
    idf = func.ln(1.0 + (stats.c.n - counts.c.df + 0.5) / (counts.c.df + 0.5))
    tf = matches.c.term_frequency
    normalization = 1.0 - b + b * DocumentChunk.lexeme_count / func.nullif(stats.c.avgdl, 0)
    score = func.sum(idf * tf * (k1 + 1.0) / (tf + k1 * normalization)).label("bm25")
    query = (
        filtered_chunks(filters).add_columns(score).join(matches, matches.c.chunk_id == DocumentChunk.id)
        .join(counts, counts.c.term == matches.c.term).join(stats, text("true"))
        .group_by(DocumentChunk.id, Document.id)
        .order_by(score.desc(), Document.title, DocumentChunk.position, DocumentChunk.id).limit(limit)
    )
    return list(session.execute(query))


def searchable_count(session: Session, filters: SearchFilters, *, identity: str | None) -> int:
    query = filtered_chunks(filters).with_only_columns(func.count())
    if identity is None:
        query = query.where(DocumentChunk.lexeme_count.is_not(None))
    else:
        query = query.where(DocumentChunk.embedding.is_not(None), Document.embedding_provider == identity)
    return session.scalar(query) or 0


def document_metadata(session: Session, ids: set[Any]) -> list[dict[str, Any]]:
    return [
        {"title": doc.title, "page_count": doc.page_count, "media_type": doc.media_type}
        for doc in session.scalars(select(Document).where(Document.id.in_(ids)).order_by(Document.title, Document.id))
    ]


class BM25Indexer:
    def __init__(self, session: Session) -> None:
        self.session = session

    def index(self, chunk: DocumentChunk) -> None:
        # Keep the complete term counts even when PostgreSQL caps positional tsvector arrays.
        statement = text("""
            SELECT word, count(*) FROM ts_debug('english', :content) AS token,
                 LATERAL unnest(token.lexemes) AS word
            GROUP BY word
        """)
        terms = list(self.session.execute(statement, {"content": chunk.content}))
        chunk.lexeme_count = sum(count for _, count in terms)
        if terms:
            self.session.execute(ChunkTerm.__table__.insert(), [
                {"id": uuid4(), "chunk_id": chunk.id, "term": term, "term_frequency": count}
                for term, count in terms
            ])

    def find_unindexed(self) -> list[DocumentChunk]:
        return list(self.session.scalars(select(DocumentChunk).where(DocumentChunk.lexeme_count.is_(None))))


def migration_revision(conn: Connection) -> str | None:
    if conn.scalar(text("SELECT to_regclass('alembic_version')")) is None:
        return None
    return conn.scalar(text("SELECT version_num FROM alembic_version"))
