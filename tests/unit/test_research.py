import json
import math
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import SecretStr, ValidationError

from erdic.agents.workflow import research
from erdic.core.config import JudgeSettings, Settings, postgres_url
from erdic.core.errors import ProviderError
from erdic.embeddings.providers import FakeEmbeddings
from erdic.evaluation.dataset import Case, RequiredEvidence
from erdic.evaluation.external import ExternalJudges
from erdic.evaluation.metrics import score
from erdic.generation.contracts import (
    Classification,
    Draft,
    Reformulation,
    Verification,
)
from erdic.retrieval.service import reciprocal_rank_fusion
from erdic.schemas.research import (
    Hit,
    ResearchRequest,
    ResearchResponse,
    SearchResponse,
)
from erdic.synthesis import validate_citations
from erdic.tools.calculator import calculate, question_calculation


def hit(text="The termination period is sixty calendar days.", name="legal.md", strategy="bm25", rank=1):
    return Hit(
        id=uuid4(), document_id=uuid4(), document_title=name, position=0, content=text,
        start_char=0, end_char=len(text), token_count=12, page_number=None, section="Termination",
        meta={}, document_metadata={}, citation_label=f"{name} · Termination", media_type="text/markdown",
        score=1.0, scores={strategy: 1.0}, ranks={strategy: rank},
    )


def test_config_and_embeddings():
    assert postgres_url("postgres://u:p@localhost/a").drivername == "postgresql+psycopg"
    with pytest.raises(ValidationError, match="require API keys"):
        Settings(_env_file=None, env="production")
    with pytest.raises(ValidationError, match="explicit CORS"):
        Settings(_env_file=None, env="production", api_keys=SecretStr("secret"), cors_origins="*")
    vec = FakeEmbeddings().embed_query("a")
    assert len(vec) == 1024 and math.isclose(sum(x * x for x in vec), 1.0)
    assert FakeEmbeddings().embed_documents(["a", "b"])[0] == vec


def test_external_judges_score_delivered_answers_and_handle_refusal(monkeypatch):
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    pytest.importorskip("ragas")
    pytest.importorskip("deepeval")
    from erdic.llm.providers import Model

    passage = hit()
    case = Case(
        id="case", type="temporal", question="What is the notice period?", answer="Sixty calendar days.",
        evidence=[RequiredEvidence(source=passage.document_title, quote=passage.content)],
    )
    response = ResearchResponse(
        question=case.question, final_answer="Sixty calendar days [1].", citations=[], confidence=1, caveats=[],
        refused=False, retry_count=0, workflow={}, tool_results=[], evidence=[passage], token_usage={},
        prompt_version="generate_answer:v3", duration_ms=1,
    )
    fact = {"statement": case.answer, "reason": "fixture support"}
    outputs = {
        "ContextPrecisionOutput": {"reason": "fixture support", "verdict": 1},
        "ContextRecallOutput": {"classifications": [{**fact, "attributed": 1}]},
        "StatementGeneratorOutput": {"statements": [case.answer]},
        "NLIStatementOutput": {"statements": [{**fact, "verdict": 1}]},
        "Truths": {"truths": [case.answer]},
        "Claims": {"claims": [case.answer]},
        "Statements": {"statements": [case.answer]},
        "Verdicts": {"verdicts": [{"verdict": "yes"}]},
        "FaithfulnessScoreReason": {"reason": "fixture support"},
        "AnswerRelevancyScoreReason": {"reason": "fixture support"},
        "ReasonScore": {"reason": "fixture support", "score": 10},
        "QualityJudgment": {
            "faithfulness": 1, "answer_relevance": 1, "answer_correctness": 1,
            "hallucination_rate": 0, "reason": "fixture support",
        },
    }

    def structured(model, system, prompt, schema):
        return schema.model_validate(outputs[schema.__name__])

    monkeypatch.setattr(Model, "generate_structured", structured)
    judge_config = Settings(_env_file=None, llm_provider="huggingface", llm_model="fixture")
    judges = ExternalJudges(judge_config)
    measures = judges.score(case, response)
    assert set(measures) == set(judges.metric_names)
    for metric in measures.values():
        assert metric.value == pytest.approx(1.0), metric.reason
    assert score(case, response, Model(judge_config))["answer_correctness"].value == 1
    refused = judges.score(case, response.model_copy(update={"refused": True}))
    assert refused["ragas_annotated_evidence_recall"].value == 1
    assert refused["deepeval_answer_correctness"].value is None


def test_rrf_rewards_consensus_and_keeps_raw_scores():
    alone, consensus, keyword = [hit(name=name, strategy="dense", rank=i)
                                 for i, name in enumerate(["first", "second", "third"], 1)]
    bm25 = [item.model_copy(update={"scores": {"bm25": 12.0}, "ranks": {"bm25": i}})
            for i, item in enumerate([keyword, consensus], 1)]
    fused = reciprocal_rank_fusion([alone, consensus, keyword], bm25, 0.65, 0.35, 60)
    assert fused[0].id == consensus.id and fused[0].scores == {"dense": 1.0, "bm25": 12, "rrf": 1 / 62}
    assert reciprocal_rank_fusion([alone], bm25, 0, 1, 60)[0].id == keyword.id


def test_standalone_judge_endpoint_requires_its_own_key():
    settings = Settings(_env_file=None, llm_provider="openai", llm_model="generator",
                        llm_base_url="https://generator.example/v1", llm_api_key=SecretStr("generator-token"))
    assert JudgeSettings(_env_file=None).apply(settings).llm_api_key.get_secret_value() == "generator-token"
    judge = JudgeSettings(_env_file=None, base_url="https://judge.example/v1").apply(settings)
    assert judge.llm_base_url == "https://judge.example/v1"
    assert not judge.llm_api_key.get_secret_value()


def test_inline_validators_require_ids_quotes_and_markers():
    passage = hit()
    draft = Draft.model_validate({"answer": "Sixty days [1].", "citations": [{"chunk_id": passage.id,
        "quote": passage.content}], "confidence": 0.8, "caveats": []})
    assert validate_citations(draft, [passage])[0].label == passage.citation_label
    assert validate_citations(draft, [hit()]) == []
    assert validate_citations(draft.model_copy(update={"answer": "Sixty days [2]."}), [passage]) == []
    assert validate_citations(draft, [passage.model_copy(update={"content": "Something else"})]) == []


def test_calculator():
    assert calculate("(80 + 14) / 2") == 47
    assert question_calculation("Calculate 8000 * 0.05.")["value"] == 400
    for expression in ("print(1)", "4 ** 1000", "1 / 0", "'a'", "10e30", "1 << 2"):
        with pytest.raises(ValueError):
            calculate(expression)


class RetrievalFixture:
    embeddings = FakeEmbeddings()

    def __init__(self, results):
        self.results = iter(results)

    def collect(self, request):
        return request

    def finish(self, request):
        hits = next(self.results)
        return SearchResponse(hits=hits, retriever=request.retriever, searchable_chunks=len(hits), reranker="none",
                              stages={}, timings_ms={}, duration_ms=0, fusion={})


class ScriptedModel:
    identity = "test-script"

    def __init__(self, *, invalid_first=False, supported=True):
        self.usage = {"input": 25}
        self.invalid_first, self.supported = invalid_first, supported
        self.generated = 0

    def generate_structured(self, system, payload, schema):
        data = json.loads(payload)
        if schema is Classification:
            return Classification(query_type="factual")
        if schema is Reformulation:
            return Reformulation(query="contract termination written notice")
        if schema is Verification:
            return Verification(supported=self.supported, reason="scripted")
        if schema is Draft:
            self.generated += 1
            evidence = data["evidence"][0]
            citations = [{"chunk_id": evidence["chunk_id"], "quote": evidence["text"]}]
            return Draft.model_validate({
                "answer": "The notice period is sixty calendar days [1].",
                "citations": [] if self.invalid_first and self.generated == 1 else citations,
                "confidence": 0.9, "caveats": [],
            })
        raise ProviderError("unsupported fixture schema")


@pytest.mark.parametrize("availability", ["found", "empty_first", "invalid_first", "unsupported"])
def test_graph_accepts_only_valid_supported_answers(availability):
    passage = hit()
    by_case = {
        "found": [[passage]], "empty_first": [[], [passage]], "invalid_first": [[passage]],
        "unsupported": [[passage], [passage]],
    }
    llm = ScriptedModel(invalid_first=availability == "invalid_first", supported=availability != "unsupported")
    response, searches = research(
        ResearchRequest(question="What is the notice period?"), RetrievalFixture(by_case[availability]), llm,
        Settings(_env_file=None, agent_max_retries=1),
    )
    assert response.refused == (availability == "unsupported")
    assert bool(response.citations) == (availability != "unsupported")
    assert response.retry_count == int(availability != "found")
    assert len(searches) == (2 if availability in {"empty_first", "unsupported"} else 1)
    if availability == "invalid_first":
        assert llm.generated == 2


def test_cross_encoder_reorders_candidates_and_retains_rrf(monkeypatch):
    from time import perf_counter

    from erdic.retrieval import service
    from erdic.schemas.research import SearchRequest

    original = [hit(name="first"), hit(name="second")]
    original[0].scores["rrf"] = 0.02
    monkeypatch.setattr(service, "load_reranker", lambda _: SimpleNamespace(predict=lambda *a, **kw: [-1, 4]))
    retriever = service.Retrieval(None, Settings(_env_file=None, reranker="cross_encoder"), FakeEmbeddings())
    run = service.SearchRun(SearchRequest(query="example"), original, 2, {}, {}, {}, perf_counter())
    response = retriever.finish(run)
    assert [item.document_title for item in response.hits] == ["second", "first"]
    assert response.stages["reranked"] and response.hits[1].scores == {"bm25": 1, "rrf": 0.02, "rerank": -1}
