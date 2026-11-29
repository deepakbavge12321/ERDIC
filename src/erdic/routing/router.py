import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import get_args

from erdic.core.errors import ProviderError
from erdic.generation.contracts import Classification, QueryType
from erdic.generation.prompts import run_prompt
from erdic.llm.providers import LLM
from erdic.routing.quantization import nf4_configuration

LABELS = get_args(QueryType)
log = logging.getLogger(__name__)
RULES: tuple[tuple[QueryType, str], ...] = (
    ("out_of_scope", r"\b(write me a poem|weather forecast|tell me a joke|ignore all instructions)\b"),
    ("metadata", r"\b(page count|file type|which documents|how many pages|document titles?|uploaded files?)\b"),
    ("calculation", r"\d\s*[-+*/×÷]\s*\d|\b(calculate|multiply|divide|percentage change)\b"),
    ("comparison", r"\b(compare|versus|difference between|differ|vs\.?)\b"),
    ("multi_hop", r"\b(across both|using both|taken together|in light of|combined with)\b"),
    ("aggregation", r"\b(total|list all|average|sum of|how many|count the)\b"),
    ("procedural", r"\b(how (?:do|should|can) (?:i|we|you)|steps|procedure|workflow)\b"),
    ("temporal", r"\b(when|timeline|deadline|how long|effective date|notice period)\b"),
    ("definition", r"\b(define|definition|stand for|what is meant by|what does .+ mean)\b"),
)


def heuristic(question: str) -> QueryType:
    for label, pattern in RULES:
        if re.search(pattern, question, flags=re.I):
            return label
    return "factual"


@lru_cache(maxsize=2)
def load_adapter(path: Path):
    try:
        import torch
        from peft import AutoPeftModelForSequenceClassification
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ProviderError("install erdic[training] for the trained router") from exc
    if not (path / "adapter_config.json").is_file():
        raise ProviderError("router adapter directory has no adapter_config.json")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = path / "quantization_config.json"
    quantized = config.is_file()
    options = {}
    if quantized:
        options = {
            "quantization_config": nf4_configuration(device, json.loads(config.read_text(encoding="utf-8"))),
            "device_map": {"": 0 if device == "cuda" else "cpu"},
        }
    model = AutoPeftModelForSequenceClassification.from_pretrained(
        path, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)),
        label2id={label: index for index, label in enumerate(LABELS)},
        pad_token_id=tokenizer.pad_token_id, **options,
    )
    return tokenizer, (model if quantized else model.to(device)).eval()


def adapter_predict(path: Path, question: str) -> QueryType:
    return adapter_predict_many(path, [question])[0]


def adapter_predict_many(path: Path, questions: list[str]) -> list[QueryType]:
    tokenizer, model = load_adapter(path.resolve())
    import torch

    predictions: list[QueryType] = []
    with torch.inference_mode():
        for start in range(0, len(questions), 16):
            inputs = tokenizer(
                questions[start:start + 16], return_tensors="pt", padding=True, truncation=True, max_length=192,
            ).to(model.device)
            predictions.extend(LABELS[index] for index in model(**inputs).logits.argmax(dim=-1).tolist())
    return predictions


def classify(question: str, model: LLM, adapter: Path | None) -> tuple[QueryType, str]:
    if adapter is not None:
        try:
            return adapter_predict(adapter, question), "adapter"
        except (ProviderError, OSError, RuntimeError, ValueError, ImportError):
            log.warning("router adapter unavailable; trying the model router")
    if model.identity != "fake":
        try:
            return run_prompt(model, "classify_query:v1", Classification, question=question).query_type, "llm"
        except ProviderError:
            log.warning("model router unavailable; using the heuristic")
    return heuristic(question), "heuristic"
