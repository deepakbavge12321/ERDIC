import re
from time import perf_counter
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from erdic.core.errors import ProviderError
from erdic.generation.contracts import Draft, Verification
from erdic.generation.prompts import run_prompt
from erdic.llm.providers import LLM
from erdic.repositories.base import AnswerRepository
from erdic.retrieval.service import Retrieval, elapsed, persist_searches
from erdic.schemas.research import (
    Citation,
    Hit,
    ResearchRequest,
    ResearchResponse,
    SearchRequest,
    SearchResponse,
)

REFUSAL = "I couldn't verify an answer from the available evidence."
GENERATION_PROMPT = "generate_answer:v3"
INLINE_CITATION = re.compile(r"\[([1-9]\d*)\]")


def generate(model: LLM, question: str, hits: list[Hit], tool_results: list[dict[str, Any]]) -> Draft:
    return run_prompt(
        model, GENERATION_PROMPT, Draft, question=question, tools=tool_results,
        evidence=[{"chunk_id": str(hit.id), "source": hit.citation_label, "text": hit.content} for hit in hits],
    )


def validate_citations(draft: Draft, hits: list[Hit]) -> list[Citation]:
    if draft.refused or not draft.citations:
        return []
    expected = {str(index) for index in range(1, len(draft.citations) + 1)}
    if set(INLINE_CITATION.findall(draft.answer)) != expected:
        return []
    by_id = {hit.id: hit for hit in hits}
    seen: set[tuple[UUID, str]] = set()
    citations = []
    for index, item in enumerate(draft.citations, 1):
        hit = by_id.get(item.chunk_id)
        quote = item.quote.strip()
        key = (item.chunk_id, quote)
        if hit is None or len(quote) < 8 or quote not in hit.content or key in seen:
            return []
        seen.add(key)
        citations.append(Citation(
            index=index, chunk_id=hit.id, document_id=hit.document_id, document_title=hit.document_title,
            label=hit.citation_label, quote=quote, page_number=hit.page_number, section=hit.section,
        ))
    return citations


def verify(
    model: LLM, question: str, draft: Draft, citations: list[Citation], tool_results: list[dict[str, Any]],
) -> Verification:
    return run_prompt(
        model, "verify_evidence:v1", Verification, question=question, answer=draft.answer, tools=tool_results,
        citations=[citation.model_dump(mode="json") for citation in citations],
    )


def response_from(
    question: str, start: float, model: LLM, evidence: list[Hit], workflow: dict[str, Any],
    draft: Draft | None, citations: list[Citation], tools: list[dict[str, Any]], attempted: bool,
) -> ResearchResponse:
    accepted = draft is not None and bool(citations) and not draft.refused
    return ResearchResponse(
        question=question, final_answer=draft.answer if draft and accepted else REFUSAL,
        citations=citations if accepted else [], confidence=draft.confidence if draft and accepted else 0,
        caveats=draft.caveats if draft and accepted else [workflow.get("reason", "No verified answer")],
        refused=not accepted, retry_count=workflow["retry_count"], workflow=workflow,
        tool_results=tools, evidence=evidence, duration_ms=elapsed(start), token_usage=model.usage.copy(),
        prompt_version=GENERATION_PROMPT if attempted else None,
    )


def persist_answer(
    session: Session, request: ResearchRequest, response: ResearchResponse, searches: list[SearchResponse],
) -> UUID:
    query = persist_searches(
        session, request.question, request.filters.model_dump(mode="json"),
        response.workflow.get("subqueries", []), searches,
    )
    query.meta = {**query.meta, "workflow": response.workflow}
    AnswerRepository(session).create(
        query_id=query.id, content=response.final_answer, confidence=response.confidence,
        citations=[citation.model_dump(mode="json") for citation in response.citations],
        token_usage=response.token_usage,
        meta={"refused": response.refused, "prompt_version": response.prompt_version,
              "caveats": response.caveats, "tools": response.tool_results},
    )
    return query.id


def single_pass(
    request: ResearchRequest, retrieval: Retrieval, model: LLM, *, dense_only: bool = False,
) -> tuple[ResearchResponse, list[SearchResponse]]:
    start = perf_counter()
    search = retrieval.search(SearchRequest(
        query=request.question, filters=request.filters, top_k=request.top_k,
        retriever="dense" if dense_only else "hybrid",
    ))
    draft = None
    citations: list[Citation] = []
    reason = "No passages were retrieved"
    verdict = "refused"
    if search.hits:
        try:
            draft = generate(model, request.question, search.hits, [])
            citations = validate_citations(draft, search.hits)
            reason = "The model declined to answer" if draft.refused else "Inline citations did not validate"
        except ProviderError:
            reason = "The answer model did not return usable structured output"
            verdict = "generation_unavailable"
    workflow = {
        "retry_count": 0, "evidence_status": "sufficient" if citations else "unverified",
        "verification_verdict": "citations_valid" if citations else verdict, "reason": "" if citations else reason,
        "retrieved": len(search.hits), "evidence": len(search.hits),
    }
    return response_from(request.question, start, model, search.hits, workflow, draft, citations, [], bool(search.hits)), [search]
