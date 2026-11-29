from typing import Any

from erdic.core.config import Settings
from erdic.evaluation.dataset import Case
from erdic.evaluation.metrics import Metric, finite_score
from erdic.llm.providers import Model
from erdic.schemas.research import ResearchResponse


class ExternalJudges:
    def __init__(self, settings: Settings) -> None:
        if settings.llm_provider != "openai":
            raise ValueError("RAGAS and DeepEval require an OpenAI-compatible judge configuration")
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        from deepeval.models.base_model import DeepEvalBaseLLM
        from deepeval.test_case import LLMTestCase
        from openai import OpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness

        class Judge(DeepEvalBaseLLM):
            def load_model(self) -> Model:
                return Model(settings)

            def get_model_name(self) -> str:
                return self.model.identity

            def generate(self, prompt: str, schema: Any = None) -> Any:
                if schema is not None:
                    return self.model.generate_structured("Evaluate this response.", prompt, schema)
                return self.model.generate("Evaluate this response.", prompt).text

            async def a_generate(self, prompt: str, schema: Any = None) -> Any:
                import asyncio

                return await asyncio.to_thread(self.generate, prompt, schema)

        self.client = OpenAI(
            api_key=settings.llm_api_key.get_secret_value() or "local-no-key",
            base_url=settings.llm_base_url or None, timeout=settings.llm_timeout_seconds,
        )
        self.ragas = Faithfulness(llm=llm_factory(settings.llm_model, client=self.client, temperature=0))
        self.deepeval = [
            ("deepeval_faithfulness", FaithfulnessMetric(model=Judge(), async_mode=False)),
            ("deepeval_answer_relevance", AnswerRelevancyMetric(model=Judge(), async_mode=False)),
        ]
        self.test_case = LLMTestCase

    def score(self, case: Case, response: ResearchResponse) -> dict[str, Metric]:
        keys = ["ragas_faithfulness", *(key for key, _ in self.deepeval)]
        if response.refused:
            return {key: Metric(None, "no answer to judge") for key in keys}
        contexts = [hit.content for hit in response.evidence]
        try:
            result = self.ragas.score(user_input=case.question, response=response.final_answer,
                                      retrieved_contexts=contexts)
            scores = {"ragas_faithfulness": finite_score(result.value, "RAGAS faithfulness")}
        except Exception as exc:
            scores = {"ragas_faithfulness": Metric(None, f"RAGAS failed ({type(exc).__name__})")}
        test_case = self.test_case(input=case.question, actual_output=response.final_answer,
                                   expected_output=case.answer, retrieval_context=contexts)
        for key, metric in self.deepeval:
            try:
                scores[key] = finite_score(metric.measure(test_case), metric.reason or "DeepEval judge")
            except Exception as exc:
                scores[key] = Metric(None, f"DeepEval failed ({type(exc).__name__})")
        return scores

    def close(self) -> None:
        self.client.close()
