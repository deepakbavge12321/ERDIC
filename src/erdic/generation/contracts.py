from typing import Literal
from uuid import UUID

from pydantic import Field, field_validator

from erdic.schemas.research import StrictModel

QueryType = Literal[
    "factual", "definition", "comparison", "aggregation", "calculation",
    "temporal", "procedural", "multi_hop", "metadata", "out_of_scope",
]


class Classification(StrictModel):
    query_type: QueryType


class Decomposition(StrictModel):
    subqueries: list[str] = Field(max_length=4)

    @field_validator("subqueries")
    @classmethod
    def valid_queries(cls, queries: list[str]) -> list[str]:
        return list(dict.fromkeys(query.strip()[:4000] for query in queries if query.strip()))


class Reformulation(StrictModel):
    query: str = Field(min_length=1, max_length=4000)


class CitationDraft(StrictModel):
    chunk_id: UUID
    quote: str = Field(min_length=1, max_length=2500)


class Draft(StrictModel):
    answer: str = Field(
        min_length=1, max_length=20000,
        description="Answer text including literal [1], [2], etc. for the corresponding citation entries.",
    )
    citations: list[CitationDraft] = Field(max_length=20)
    confidence: float = Field(ge=0, le=1)
    caveats: list[str] = Field(max_length=8)
    refused: bool = False


class Verification(StrictModel):
    supported: bool
    reason: str


class QualityJudgment(StrictModel):
    faithfulness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)
    answer_correctness: float = Field(ge=0, le=1)
    hallucination_rate: float = Field(ge=0, le=1)
    reason: str
