import math
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from time import perf_counter
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from erdic.core import observability
from erdic.core.config import EMBEDDING_DIMENSIONS, Settings
from erdic.core.errors import ErdicError, ProviderError
from erdic.db.models import Document, DocumentChunk, Query
from erdic.embeddings.providers import Embeddings
from erdic.repositories.base import QueryRepository, RetrievalResultRepository
from erdic.repositories.search import bm25_rows, dense_rows, searchable_count
from erdic.schemas.research import ChunkView, Hit, SearchRequest, SearchResponse


def elapsed(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


def hit_from(chunk: DocumentChunk, doc: Document, strategy: str, value: float, rank: int) -> Hit:
    labels = [doc.title, chunk.section, f"p.{chunk.page_number}" if chunk.page_number else None]
    similarity = 1.0 - value if strategy == "dense" else None
    score = similarity if similarity is not None else value
    return Hit(
        **ChunkView.model_validate(chunk).model_dump(), document_title=doc.title, media_type=doc.media_type,
        document_metadata=doc.meta, citation_label=" · ".join(label for label in labels if label),
        score=score, similarity=similarity, distance=value if strategy == "dense" else None,
        scores={strategy: score}, ranks={strategy: rank},
    )


def reciprocal_rank_fusion(
    dense: list[Hit], bm25: list[Hit], dense_weight: float, bm25_weight: float, k: int,
) -> list[Hit]:
    combined: dict[UUID, Hit] = {}
    scale = max(dense_weight, bm25_weight)
    weights = [dense_weight / scale, bm25_weight / scale]
    total = sum(weights)
    for hits, weight in zip((dense, bm25), weights, strict=True):
        if not weight:
            continue
        for rank, hit in enumerate(hits, 1):
            item = combined.setdefault(hit.id, hit.model_copy(deep=True))
            item.scores.update(hit.scores)
            item.ranks.update(hit.ranks)
            item.scores["rrf"] = item.scores.get("rrf", 0) + (weight / total) / (k + rank)
            item.score = item.scores["rrf"]
    return sorted(combined.values(), key=lambda hit: (-hit.score, hit.document_title, hit.position, hit.id))


@lru_cache(maxsize=2)
def load_reranker(model: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise ProviderError("install erdic[embeddings] for cross-encoder reranking") from exc
    return CrossEncoder(model)


@dataclass
class SearchRun:
    request: SearchRequest
    hits: list[Hit]
    count: int
    stages: dict[str, int | bool]
    timings: dict[str, float]
    fusion: dict[str, float | int]
    start: float


class Retrieval:
    def __init__(self, session: Session, settings: Settings, embeddings: Embeddings) -> None:
        self.session, self.settings, self.embeddings = session, settings, embeddings

    def collect(self, request: SearchRequest) -> SearchRun:
        settings, config = self.settings, request.fusion
        start = perf_counter()
        observability.retrievals.labels(strategy=request.retriever).inc()
        dense_weight = config.dense_weight if config.dense_weight is not None else settings.fusion_dense_weight
        bm25_weight = config.bm25_weight if config.bm25_weight is not None else settings.fusion_bm25_weight
        if not (dense_weight or bm25_weight):
            raise ErdicError("invalid_fusion", "at least one fusion weight must be positive", 422)
        use_dense = request.retriever == "dense" or (request.retriever == "hybrid" and dense_weight > 0)
        use_bm25 = request.retriever == "bm25" or (request.retriever == "hybrid" and bm25_weight > 0)
        if request.min_similarity is not None and not use_dense:
            raise ErdicError("invalid_threshold", "min_similarity requires a dense search leg", 422)
        k = config.rrf_k or settings.fusion_rrf_k
        candidates = config.candidates or settings.fusion_candidates
        top_k = request.top_k or settings.retrieval_top_k
        limit = max(candidates, top_k) if request.retriever == "hybrid" else top_k
        identity = self.embeddings.identity
        timings: dict[str, float] = {}
        dense: list[Hit] = []
        bm25: list[Hit] = []
        if use_dense:
            clock = perf_counter()
            vector = self.embeddings.embed_query(request.query)
            if len(vector) != EMBEDDING_DIMENSIONS or not all(math.isfinite(x) for x in vector) or not any(vector):
                raise ProviderError("embedding provider returned an invalid query vector")
            selective = request.filters != type(request.filters)()
            ef_search = max(limit, settings.retrieval_ef_search_filtered if selective else 40)
            rows = dense_rows(self.session, request.filters, vector, limit, request.min_similarity, ef_search, identity)
            dense = [hit_from(chunk, doc, "dense", score, rank) for rank, (chunk, doc, score) in enumerate(rows, 1)]
            timings["dense"] = elapsed(clock)
        if use_bm25:
            clock = perf_counter()
            rows = bm25_rows(self.session, request.filters, request.query, limit, settings.bm25_k1, settings.bm25_b)
            bm25 = [hit_from(chunk, doc, "bm25", float(score), rank)
                    for rank, (chunk, doc, score) in enumerate(rows, 1)]
            timings["bm25"] = elapsed(clock)
        clock = perf_counter()
        if request.retriever == "hybrid":
            results = reciprocal_rank_fusion(dense, bm25, dense_weight, bm25_weight, k)[:limit]
            timings["fusion"] = elapsed(clock)
        else:
            results = dense if use_dense else bm25
        return SearchRun(
            request, results, searchable_count(self.session, request.filters, identity=None if use_bm25 else identity),
            {"dense": len(dense), "bm25": len(bm25), "fused": len(results)},
            timings, {"dense_weight": dense_weight, "bm25_weight": bm25_weight, "rrf_k": k, "candidates": limit}, start,
        )

    def finish(self, run: SearchRun, *, allow_rerank: bool = True) -> SearchResponse:
        request, hits = run.request, run.hits
        reranked = allow_rerank and request.retriever == "hybrid" and self.settings.reranker != "none" and bool(hits)
        if reranked:
            clock = perf_counter()
            try:
                model = load_reranker(self.settings.reranker_model)
                predictions = model.predict([(request.query, hit.content) for hit in hits], show_progress_bar=False)
                scores = [float(score) for score in predictions]
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                raise ProviderError("cross-encoder could not score retrieval candidates") from exc
            if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
                raise ProviderError("cross-encoder returned invalid scores")
            for hit, score in zip(hits, scores, strict=True):
                hit.scores["rerank"] = score
                hit.score = score
            hits = sorted(hits, key=lambda hit: -hit.score)
            run.timings["rerank"] = elapsed(clock)
        hits = hits[:request.top_k or self.settings.retrieval_top_k]
        response = SearchResponse(
            hits=hits, retriever=request.retriever, searchable_chunks=run.count,
            reranker=self.settings.reranker if reranked else "none",
            stages={**run.stages, "returned": len(hits), "reranked": reranked},
            timings_ms=run.timings, duration_ms=elapsed(run.start), fusion=run.fusion,
        )
        if request.persist:
            response.query_id = persist_searches(self.session, request.query, request.filters.model_dump(mode="json"), [],
                                                 [response]).id
        return response

    def search(self, request: SearchRequest, *, allow_rerank: bool = True) -> SearchResponse:
        return self.finish(self.collect(request), allow_rerank=allow_rerank)


def persist_searches(
    session: Session, question: str, filters: dict[str, Any], subqueries: list[str],
    results: list[SearchResponse],
) -> Query:
    query = QueryRepository(session).create(
        question=question, filters=filters, subqueries=subqueries,
        meta={"erdic_version": version("erdic"), "retrieval": [
            run.model_dump(exclude={"hits", "query_id"}, mode="json") for run in results
        ]},
    )
    repository = RetrievalResultRepository(session)
    for run_index, run in enumerate(results, 1):
        strategy = "RERANK" if run.stages["reranked"] else run.retriever.upper()
        for rank, hit in enumerate(run.hits, 1):
            repository.create(
                query_id=query.id, chunk_id=hit.id, document_title=hit.document_title, rank=rank,
                strategy=strategy, score=hit.score, scores=hit.scores, ranks=hit.ranks,
                meta={"search": run_index},
            )
    return query
