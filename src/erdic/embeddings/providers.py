import hashlib
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from erdic.core.config import EMBEDDING_DIMENSIONS, Settings
from erdic.core.errors import ProviderError


class Embeddings(Protocol):
    identity: str

    def embed_query(self, query: str) -> list[float]: ...
    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]: ...


class FakeEmbeddings:
    identity = "fake"

    def embed_query(self, query: str) -> list[float]:
        raw = hashlib.shake_256(query.encode()).digest(EMBEDDING_DIMENSIONS)
        centered = [value - 127.5 for value in raw]
        norm = math.sqrt(sum(value * value for value in centered))
        return [value / norm for value in centered]

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        return [self.embed_query(document) for document in documents]


@lru_cache(maxsize=2)
def load_encoder(model: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ProviderError("install erdic[embeddings] for sentence-transformers") from exc
    return SentenceTransformer(model)


class SentenceEmbeddings:
    def __init__(self, model: str) -> None:
        self.identity = f"sentence_transformers:{model}"
        self.encoder = load_encoder(model)
        width = self.encoder.get_sentence_embedding_dimension()
        if width != EMBEDDING_DIMENSIONS:
            raise ProviderError(f"embedding model width {width} does not match {EMBEDDING_DIMENSIONS}")
        name = model.lower()
        self.query_prefix = ""
        self.document_prefix = ""
        if "e5-" in name:
            self.query_prefix, self.document_prefix = "query: ", "passage: "
        elif "bge" in name:
            self.query_prefix = "Represent this sentence for searching relevant passages: "

    def embed_query(self, query: str) -> list[float]:
        return self.encoder.encode(
            self.query_prefix + query, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        return self.encoder.encode(
            [self.document_prefix + doc for doc in documents],
            normalize_embeddings=True, show_progress_bar=False,
        ).tolist()


def build_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "fake":
        return FakeEmbeddings()
    return SentenceEmbeddings(settings.embedding_model)
