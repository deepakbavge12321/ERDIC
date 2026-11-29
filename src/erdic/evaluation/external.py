import asyncio
from typing import Any

from erdic.core.config import Settings
from erdic.evaluation.dataset import Case
from erdic.evaluation.metrics import Metric, finite_score, matches
from erdic.llm.providers import Model, Schema
from erdic.schemas.research import ResearchResponse


class ExternalJudges:
    def __init__(self, settings: Settings) -> None:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval
        from deepeval.models.base_model import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase, SingleTurnParams
        from ragas.dataset_schema import SingleTurnSample
        from ragas.llms.base import InstructorBaseRagasLLM
        from ragas.metrics import IDBasedContextRecall
        from ragas.metrics.collections import (
            ContextPrecisionWithReference,
            ContextRecall,
            Faithfulness,
        )

        model = Model(settings)

        class RagasJudge(InstructorBaseRagasLLM):
            def generate(self, prompt: str, response_model: type[Schema]) -> Schema:
                return model.generate_structured("Evaluate the supplied data.", prompt, response_model)

            async def agenerate(self, prompt: str, response_model: type[Schema]) -> Schema:
                return await asyncio.to_thread(self.generate, prompt, response_model)

        class DeepEvalJudge(DeepEvalBaseLLM):
            def load_model(self) -> Model:
                return model

            def get_model_name(self) -> str:
                return self.model.identity

            def generate(self, prompt: str, schema: Any = None) -> Any:
                if schema is not None:
                    return self.model.generate_structured("Evaluate the supplied data.", prompt, schema)
                return self.model.generate("Evaluate the supplied data.", prompt).text

            async def a_generate(self, prompt: str, schema: Any = None) -> Any:
                return await asyncio.to_thread(self.generate, prompt, schema)

        self.has_model = model.identity != "fake"
        self.id_recall = IDBasedContextRecall()
        self.sample = SingleTurnSample
        ragas = RagasJudge()
        self.ragas_retrieval = (
            ("ragas_context_precision", ContextPrecisionWithReference(llm=ragas)),
            ("ragas_context_recall", ContextRecall(llm=ragas)),
        )
        self.ragas_faithfulness = Faithfulness(llm=ragas)
        judge = DeepEvalJudge()
        self.deepeval = (
            ("deepeval_faithfulness", FaithfulnessMetric(model=judge, async_mode=False)),
            ("deepeval_answer_relevance", AnswerRelevancyMetric(model=judge, async_mode=False)),
            ("deepeval_answer_correctness", GEval(
                name="Answer correctness",
                model=judge,
                evaluation_params=[
                    SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT,
                ],
                evaluation_steps=[
                    "Compare the factual claims in the actual answer with the expected answer.",
                    "Check every required fact, number, unit, and condition. Allow equivalent wording.",
                    "Penalize factual contradictions, missing required facts, and unsupported additions.",
                ],
                async_mode=False,
            )),
        )
        self.test_case = LLMTestCase
        self.metric_names = (
            "ragas_annotated_evidence_recall", "ragas_faithfulness",
            *(key for key, _ in self.ragas_retrieval), *(key for key, _ in self.deepeval),
        )

    def score(self, case: Case, response: ResearchResponse) -> dict[str, Metric]:
        scores = dict.fromkeys(self.metric_names, Metric(None, "no real judge configured"))
        if case.evidence:
            reference_ids = [str(i) for i in range(len(case.evidence))]
            covered = [
                id for id, item in zip(reference_ids, case.evidence, strict=True)
                if any(matches(hit, item.source, item.quote) for hit in response.evidence)
            ]
            value = self.id_recall.single_turn_score(
                self.sample(retrieved_context_ids=covered, reference_context_ids=reference_ids),
            )
            scores["ragas_annotated_evidence_recall"] = finite_score(value, "RAGAS ID recall over annotated excerpts")
        else:
            scores["ragas_annotated_evidence_recall"] = Metric(None, "no reference excerpts for this question")
        if not self.has_model:
            return scores

        contexts = [hit.content for hit in response.evidence]
        retrieval_inputs = {"user_input": case.question, "retrieved_contexts": contexts, "reference": case.answer}
        for key, metric in self.ragas_retrieval:
            scores[key] = self.score_ragas(metric, **retrieval_inputs) if case.answer and contexts else Metric(
                None, "reference answer and retrieved contexts are required",
            )

        if response.refused:
            for key in ("ragas_faithfulness", *(key for key, _ in self.deepeval)):
                scores[key] = Metric(None, "no answer to judge")
            return scores

        scores["ragas_faithfulness"] = self.score_ragas(
            self.ragas_faithfulness, user_input=case.question, response=response.final_answer, retrieved_contexts=contexts,
        )
        sample = self.test_case(input=case.question, actual_output=response.final_answer,
                                expected_output=case.answer, retrieval_context=contexts)
        for key, metric in self.deepeval:
            if key == "deepeval_answer_correctness" and case.answer is None:
                scores[key] = Metric(None, "no reference answer for this question")
                continue
            try:
                value = metric.measure(sample, _show_indicator=False, _log_metric_to_confident=False)
                scores[key] = finite_score(value, metric.reason or "DeepEval judge")
            except Exception as exc:
                scores[key] = Metric(None, f"DeepEval failed ({type(exc).__name__})")
        return scores

    @staticmethod
    def score_ragas(metric: Any, **sample: Any) -> Metric:
        try:
            result = metric.score(**sample)
            return finite_score(result.value, result.reason or f"RAGAS {metric.name}")
        except Exception as exc:
            return Metric(None, f"RAGAS failed ({type(exc).__name__})")
