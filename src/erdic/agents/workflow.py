import logging
import re
from itertools import zip_longest
from time import perf_counter
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from erdic.core import observability
from erdic.core.config import Settings
from erdic.core.errors import ProviderError
from erdic.generation.contracts import Decomposition, Draft, QueryType, Reformulation
from erdic.generation.prompts import run_prompt
from erdic.llm.providers import LLM
from erdic.repositories.search import document_metadata
from erdic.retrieval.service import Retrieval, SearchRun
from erdic.routing.router import classify
from erdic.schemas.research import (
    Citation,
    Hit,
    ResearchRequest,
    ResearchResponse,
    Retriever,
    SearchRequest,
    SearchResponse,
)
from erdic.synthesis import generate, response_from, validate_citations, verify
from erdic.tools.calculator import question_calculation

logger = logging.getLogger(__name__)
COMPLEX = {"comparison", "multi_hop", "aggregation"}


class ResearchState(TypedDict, total=False):
    question: str
    query_type: QueryType
    router: str
    subqueries: list[str]
    strategy: Retriever
    current_queries: list[str]
    candidates: list[SearchRun]
    searches: list[SearchResponse]
    evidence: list[Hit]
    retrieved: int
    tool_results: list[dict[str, Any]]
    draft: Draft | None
    citations: list[Citation]
    attempted: bool
    retry_count: int
    reason: str
    evidence_status: str
    verdict: str | None
    revised_queries: list[str]


def research(
    request: ResearchRequest, retrieval: Retrieval, model: LLM, settings: Settings,
) -> tuple[ResearchResponse, list[SearchResponse]]:
    start = perf_counter()

    def query_understanding(state: ResearchState) -> ResearchState:
        question = " ".join(state["question"].split())
        return {"question": question, "subqueries": [], "retry_count": 0, "searches": [],
                "revised_queries": [], "verdict": None, "attempted": False}

    def query_classification(state: ResearchState) -> ResearchState:
        kind, router = classify(state["question"], model, settings.router_adapter_dir)
        return {"query_type": kind, "router": router}

    def query_decomposition(state: ResearchState) -> ResearchState:
        question = state["question"]
        try:
            pieces = run_prompt(model, "decompose_query:v1", Decomposition, question=question).subqueries
        except ProviderError:
            pieces = re.split(r"\s+(?:versus|vs\.?|compared with|and)\s+", question, maxsplit=2, flags=re.I)
        return {"subqueries": [part.strip() for part in pieces if part.strip() and part.strip() != question]}

    def retrieval_strategy(state: ResearchState) -> ResearchState:
        strategy: Retriever = "bm25" if state["query_type"] == "metadata" else "hybrid"
        return {"strategy": strategy, "current_queries": [state["question"], *state["subqueries"]]}

    def hybrid_retrieval(state: ResearchState) -> ResearchState:
        runs = [retrieval.collect(SearchRequest(
            query=question, retriever=state["strategy"], filters=request.filters, top_k=request.top_k,
        )) for question in dict.fromkeys(state["current_queries"])]
        return {"candidates": runs}

    def reranking(state: ResearchState) -> ResearchState:
        results = [retrieval.finish(candidate) for candidate in state["candidates"]]
        seen = dict.fromkeys(hit.id for run in results for hit in run.hits)
        supported: dict[Any, Hit] = {}
        lexical_only = retrieval.embeddings.identity == "fake"
        lists = [run.hits for run in results]
        for group in zip_longest(*lists):
            for hit in group:
                if hit is not None and ("bm25" in hit.scores or not lexical_only):
                    supported.setdefault(hit.id, hit)
        evidence = list(supported.values())[:request.top_k or settings.retrieval_top_k]
        return {
            "searches": [*state["searches"], *results], "evidence": evidence, "retrieved": len(seen),
            "evidence_status": "sufficient" if evidence else "insufficient", "draft": None,
            "citations": [], "tool_results": [], "verdict": None,
            "reason": "" if evidence else "No relevant evidence was retrieved",
        }

    def tool_execution(state: ResearchState) -> ResearchState:
        output: list[dict[str, Any]] = []
        if state["query_type"] == "calculation":
            calculation = question_calculation(state["question"])
            if calculation is not None:
                output.append(calculation)
        if state["query_type"] == "metadata":
            ids = {hit.document_id for hit in state["evidence"]}
            output.append({"tool": "document_metadata", "documents": document_metadata(retrieval.session, ids)})
        return {"tool_results": output}

    def answer_generation(state: ResearchState) -> ResearchState:
        retry = state["retry_count"]
        if state.get("verdict") in {"invalid_citations", "generation_unavailable"}:
            observability.retries.labels(kind="regenerate").inc()
            retry += 1
        try:
            draft = generate(model, state["question"], state["evidence"], state["tool_results"])
            return {"draft": draft, "citations": [], "attempted": True, "retry_count": retry}
        except ProviderError:
            return {"draft": None, "citations": [], "attempted": True, "retry_count": retry}

    def citation_validation(state: ResearchState) -> ResearchState:
        draft = state["draft"]
        citations = validate_citations(draft, state["evidence"]) if draft else []
        if citations:
            return {"citations": citations}
        if draft is None:
            return {"citations": [], "verdict": "generation_unavailable",
                    "reason": "The answer model did not return usable structured output"}
        elif draft.refused:
            reason = "The answer model found insufficient evidence"
        else:
            reason = "Inline citations did not validate"
        return {"citations": [], "verdict": "invalid_citations", "reason": reason}

    def evidence_verification(state: ResearchState) -> ResearchState:
        draft = state["draft"]
        assert draft is not None
        try:
            verdict = verify(model, state["question"], draft, state["citations"], state["tool_results"])
        except ProviderError:
            return {"verdict": "unavailable", "reason": "The evidence verifier could not assess the answer"}
        return {"verdict": "supported" if verdict.supported else "unsupported",
                "reason": "" if verdict.supported else "The cited passages did not support the answer"}

    def query_reformulation(state: ResearchState) -> ResearchState:
        retry = state["retry_count"] + 1
        observability.retries.labels(kind="reformulate").inc()
        try:
            new = run_prompt(
                model, "reformulate_query:v1", Reformulation, question=state["question"],
                previous=state["current_queries"], reason=state["reason"],
            ).query.strip()
        except ProviderError:
            new = ""
        if not new or new in state["current_queries"] or new in state["revised_queries"]:
            words = re.findall(r"[\w'-]+", state["question"])
            stop = {"the", "a", "is", "are", "what", "how", "which", "who", "when", "for", "of", "it"}
            keywords = [word for word in words if word.lower() not in stop]
            new = " ".join(keywords[retry - 1:] or keywords or words) or state["question"]
        return {"current_queries": [new, *state["subqueries"]], "retry_count": retry,
                "revised_queries": [*state["revised_queries"], new]}

    def finalize(state: ResearchState) -> ResearchState:
        supported = state.get("verdict") == "supported"
        return {"draft": state.get("draft") if supported else None,
                "citations": state.get("citations", []) if supported else []}

    def retry_or_finalize(state: ResearchState) -> Literal["query_reformulation", "finalize"]:
        return "query_reformulation" if state["retry_count"] < settings.agent_max_retries else "finalize"

    def after_rank(state: ResearchState) -> Literal["tool_execution", "query_reformulation", "finalize"]:
        return "tool_execution" if state["evidence"] else retry_or_finalize(state)

    def after_citations(state: ResearchState) -> Literal["evidence_verification", "answer_generation", "query_reformulation", "finalize"]:
        if state["citations"]:
            return "evidence_verification"
        if state["draft"] and state["draft"].refused:
            return retry_or_finalize(state)
        if state["retry_count"] < settings.agent_max_retries:
            return "answer_generation"
        return "finalize"

    graph = StateGraph(ResearchState)
    for node in (query_understanding, query_classification, query_decomposition, retrieval_strategy,
                 hybrid_retrieval, reranking, tool_execution, answer_generation, citation_validation,
                 evidence_verification, query_reformulation, finalize):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "query_understanding")
    graph.add_edge("query_understanding", "query_classification")
    graph.add_conditional_edges(
        "query_classification",
        lambda state: "query_decomposition" if state["query_type"] in COMPLEX else "retrieval_strategy",
        ["query_decomposition", "retrieval_strategy"],
    )
    graph.add_edge("query_decomposition", "retrieval_strategy")
    graph.add_edge("retrieval_strategy", "hybrid_retrieval")
    graph.add_edge("hybrid_retrieval", "reranking")
    graph.add_conditional_edges("reranking", after_rank)
    graph.add_edge("tool_execution", "answer_generation")
    graph.add_edge("answer_generation", "citation_validation")
    graph.add_conditional_edges("citation_validation", after_citations)
    graph.add_conditional_edges(
        "evidence_verification",
        lambda state: "finalize" if state["verdict"] == "supported" else retry_or_finalize(state),
        ["finalize", "query_reformulation"],
    )
    graph.add_edge("query_reformulation", "hybrid_retrieval")
    graph.add_edge("finalize", END)
    final = graph.compile().invoke({"question": request.question}, {"recursion_limit": 25 + 10 * settings.agent_max_retries})
    workflow = {
        "query_type": final["query_type"], "router": final["router"], "subqueries": final["subqueries"],
        "retry_count": final["retry_count"], "evidence_status": final["evidence_status"],
        "verification_verdict": final["verdict"], "reason": final["reason"],
        "retrieved": final["retrieved"], "evidence": len(final["evidence"]),
        "revised_queries": final["revised_queries"], "retriever": final["strategy"],
    }
    response = response_from(request.question, start, model, final["evidence"], workflow, final.get("draft"),
                             final["citations"], final["tool_results"], final["attempted"])
    observability.workflows.labels(outcome="refused" if response.refused else "answered").inc()
    logger.info("research finished router=%s verdict=%s retries=%d",
                workflow["router"], workflow["verification_verdict"], workflow["retry_count"])
    return response, final["searches"]
