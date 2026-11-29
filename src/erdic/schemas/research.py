from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Status = Literal["PENDING", "CHUNKED", "EMBEDDED", "READY"]
Retriever = Literal["hybrid", "dense", "bm25"]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DocumentView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    title: str
    status: Status
    media_type: str
    byte_size: int
    page_count: int | None
    created_at: datetime
    updated_at: datetime
    meta: dict[str, Any]


class ChunkView(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    document_id: UUID
    position: int
    content: str
    page_number: int | None
    section: str | None
    token_count: int
    start_char: int
    end_char: int
    meta: dict[str, Any]


class SearchFilters(StrictModel):
    document_ids: list[UUID] | None = None
    statuses: list[Status] | None = Field(default_factory=lambda: ["READY"])
    document_metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_metadata: dict[str, Any] = Field(default_factory=dict)
    page_number: int | None = Field(None, ge=1)


class Fusion(StrictModel):
    dense_weight: float | None = Field(None, ge=0, allow_inf_nan=False)
    bm25_weight: float | None = Field(None, ge=0, allow_inf_nan=False)
    rrf_k: int | None = Field(None, ge=1)
    candidates: int | None = Field(None, ge=1, le=200)


class SearchRequest(StrictModel):
    query: Question
    retriever: Retriever = "hybrid"
    top_k: int | None = Field(None, ge=1, le=200)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    min_similarity: float | None = Field(None, ge=-1, le=1)
    fusion: Fusion = Field(default_factory=Fusion)
    persist: bool = False

    @model_validator(mode="after")
    def valid_threshold(self) -> "SearchRequest":
        if self.retriever == "bm25" and self.min_similarity is not None:
            raise ValueError("min_similarity requires a dense search leg")
        return self


class ResearchRequest(StrictModel):
    question: Question
    top_k: int | None = Field(None, ge=1, le=200)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class Hit(ChunkView):
    document_title: str
    media_type: str
    document_metadata: dict[str, Any]
    citation_label: str
    score: float
    similarity: float | None = None
    distance: float | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    ranks: dict[str, int] = Field(default_factory=dict)


class SearchResponse(StrictModel):
    hits: list[Hit]
    retriever: Retriever
    searchable_chunks: int
    reranker: str
    stages: dict[str, int | bool]
    timings_ms: dict[str, float]
    duration_ms: float
    fusion: dict[str, float | int]
    query_id: UUID | None = None


class Citation(StrictModel):
    index: int
    chunk_id: UUID
    document_id: UUID
    document_title: str
    label: str
    quote: str
    page_number: int | None
    section: str | None


class ResearchResponse(StrictModel):
    question: str
    final_answer: str
    citations: list[Citation]
    confidence: float
    caveats: list[str]
    refused: bool
    retry_count: int
    workflow: dict[str, Any]
    tool_results: list[dict[str, Any]]
    evidence: list[Hit]
    token_usage: dict[str, int]
    prompt_version: str | None
    duration_ms: float
    query_id: UUID | None = None
