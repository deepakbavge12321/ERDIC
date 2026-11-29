import math
from dataclasses import asdict, dataclass
from typing import Any

from erdic.core.errors import ProviderError
from erdic.evaluation.dataset import Case
from erdic.generation.contracts import QualityJudgment
from erdic.generation.prompts import run_prompt
from erdic.llm.providers import LLM
from erdic.schemas.research import Hit, ResearchResponse


@dataclass
class Metric:
    value: float | None
    reason: str

    def model_dump(self) -> dict[str, Any]:
        return asdict(self)


def matches(hit: Hit, source: str, quote: str) -> bool:
    return hit.document_title == source and quote in hit.content


def score(case: Case, response: ResearchResponse, judge: LLM) -> dict[str, Metric]:
    hits = response.evidence
    required = case.evidence
    relevant = [hit for hit in hits if any(matches(hit, item.source, item.quote) for item in required)]
    relevant_ids = {hit.id for hit in relevant}
    first_relevant_rank = next((rank for rank, hit in enumerate(hits, 1) if hit.id in relevant_ids), None)
    covered = sum(any(matches(hit, item.source, item.quote) for hit in hits) for item in required)
    by_chunk = {hit.id: hit for hit in hits}
    citation_correct = [
        citation.chunk_id in by_chunk
        and by_chunk[citation.chunk_id].document_title == citation.document_title
        and citation.quote in by_chunk[citation.chunk_id].content
        and any(item.source == citation.document_title
                and (citation.quote in item.quote or item.quote in citation.quote) for item in required)
        for citation in response.citations
    ]
    refusal = Metric(float(response.refused == (case.answer is None)), "expected versus observed refusal")
    if response.workflow.get("verification_verdict") in {"generation_unavailable", "unavailable"}:
        refusal = Metric(None, "model failure prevented a valid refusal assessment")
    measures = {
        "context_precision": Metric(len(relevant) / len(hits), "fraction of retrieved passages with annotated evidence")
        if hits else Metric(None, "no evidence was returned"),
        "context_recall": Metric(covered / len(required), "fraction of required excerpts retrieved")
        if required else Metric(None, "no reference excerpts for an unanswerable question"),
        "reciprocal_rank": Metric(
            1 / first_relevant_rank if first_relevant_rank else 0.0, "reciprocal rank of the first annotated passage",
        ) if required else Metric(None, "no reference excerpts for an unanswerable question"),
        "citation_correctness": Metric(sum(citation_correct) / len(citation_correct), "verbatim and relevant to annotated evidence")
        if citation_correct else Metric(None, "no citations were returned"),
        "refusal_correctness": refusal,
        "latency_ms": Metric(response.duration_ms, "wall time including retrieval, generation and workflow verification"),
        "input_tokens": Metric(response.token_usage.get("input"), "provider-reported input tokens" if "input" in response.token_usage
                               else "provider did not report input tokens"),
        "output_tokens": Metric(response.token_usage.get("output"), "provider-reported output tokens" if "output" in response.token_usage
                                else "provider did not report output tokens"),
    }
    keys = ("faithfulness", "answer_relevance", "hallucination_rate", "answer_correctness")
    reason = ""
    if response.refused:
        reason = "no answer to judge"
    elif judge.identity == "fake":
        reason = "offline fake provider cannot judge answer quality"
    else:
        try:
            output = run_prompt(
                judge, "judge_quality:v2", QualityJudgment, question=case.question,
                reference=case.answer, answer=response.final_answer, evidence=[hit.content for hit in hits],
            )
        except ProviderError:
            reason = "judge did not return valid output"
        else:
            measures.update({key: Metric(getattr(output, key), output.reason) for key in keys})
    if reason:
        measures.update({key: Metric(None, reason) for key in keys})
    if case.answer is None:
        measures["answer_correctness"] = Metric(None, "no reference answer for this question")
    return measures


def finite_score(value: Any, reason: str) -> Metric:
    if isinstance(value, (float, int)) and math.isfinite(value) and 0 <= value <= 1:
        return Metric(float(value), reason)
    return Metric(None, "judge did not return a finite score in [0, 1]")
