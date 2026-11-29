import math
from uuid import UUID

from sqlalchemy.orm import Session

from erdic.core.config import EMBEDDING_DIMENSIONS, Settings
from erdic.core.errors import ErdicError, ProviderError
from erdic.db.models import Document
from erdic.embeddings.providers import Embeddings
from erdic.ingestion.parsing import chunk_spans, parse_file
from erdic.repositories.base import DocumentChunkRepository, DocumentRepository
from erdic.repositories.search import BM25Indexer

BATCH_SIZE = 32


class Ingestion:
    def __init__(self, session: Session, settings: Settings, embeddings: Embeddings) -> None:
        self.session, self.settings, self.embeddings = session, settings, embeddings
        self.documents = DocumentRepository(session)
        self.chunks = DocumentChunkRepository(session)

    def parse(self, id: UUID, *, replace: bool = False) -> Document:
        document = self.documents.get_or_raise(id, lock=True)
        if document.status != "PENDING" and not replace:
            raise ErdicError("already_parsed", "set replace=true to re-chunk this document", 409)
        path = self.settings.upload_dir / document.storage_key
        if not path.is_file():
            raise ErdicError("missing_file", "document bytes are missing", 409)
        spans, pages, meta = parse_file(path, document.media_type)
        chunks = chunk_spans(spans, self.settings)
        if document.status != "PENDING":
            self.chunks.delete_for_document(id)
        index = BM25Indexer(self.session)
        for chunk in self.chunks.create_many([dict(item, document_id=id) for item in chunks]):
            index.index(chunk)
        document.status = "CHUNKED"
        document.page_count = pages
        document.embedding_provider = None
        document.meta = {
            **document.meta, **meta,
            "chunking": {
                "tokenizer": self.settings.tokenizer, "size": self.settings.chunk_size_tokens,
                "overlap": self.settings.chunk_overlap_tokens,
            },
        }
        self.session.flush()
        return document

    def embed(self, id: UUID, *, replace: bool = False) -> Document:
        document = self.documents.get_or_raise(id, lock=True)
        if document.status == "PENDING":
            raise ErdicError("not_parsed", "parse the document first", 409)
        identity = self.embeddings.identity
        if document.embedding_provider not in (None, identity) and not replace:
            raise ErdicError("embedding_mismatch", "set replace=true to change the embedding provider", 409)
        if replace:
            chunks = self.chunks.for_document(id)
        else:
            chunks = self.chunks.missing_embeddings(id)
        unique = list(dict.fromkeys(chunk.content for chunk in chunks))
        vectors: dict[str, list[float]] = {}
        for start in range(0, len(unique), BATCH_SIZE):
            batch = unique[start:start + BATCH_SIZE]
            cached = self.chunks.known_embeddings(batch, identity, id if replace else None)
            missing = [text for text in batch if text not in cached]
            embedded = self.embeddings.embed_documents(missing) if missing else []
            if len(embedded) != len(missing):
                raise ProviderError("embedding provider returned the wrong batch size")
            for vector in embedded:
                if (len(vector) != EMBEDDING_DIMENSIONS or not all(math.isfinite(value) for value in vector)
                        or not any(vector)):
                    raise ProviderError("embedding provider returned an invalid vector")
            vectors.update(cached)
            vectors.update(zip(missing, embedded, strict=True))
        for chunk in chunks:
            self.chunks.set_embedding(chunk, vectors[chunk.content])
        document.embedding_provider = identity
        self.session.flush()
        count = self.chunks.embedded_count(id)
        total = self.chunks.count_for_document(id)
        document.status = "READY" if count and count == total else "EMBEDDED"
        self.session.flush()
        return document

    def ingest(self, id: UUID, *, replace: bool = False) -> Document:
        self.parse(id, replace=replace)
        return self.embed(id)
