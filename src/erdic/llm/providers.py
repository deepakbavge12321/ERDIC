import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from erdic.core import observability
from erdic.core.config import Settings
from erdic.core.errors import ProviderError

Schema = TypeVar("Schema", bound=BaseModel)


@dataclass
class Completion:
    text: str
    usage: dict[str, int] = field(default_factory=dict)


class LLM(Protocol):
    identity: str
    usage: dict[str, int]

    def generate(self, system: str, payload: str) -> Completion: ...
    def generate_structured(self, system: str, payload: str, schema: type[Schema]) -> Schema: ...


class Model:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.identity = (f"{settings.llm_provider}:{settings.llm_model}"
                         if settings.llm_provider != "fake" else "fake")
        self.usage: dict[str, int] = {}

    def generate(self, system: str, payload: str) -> Completion:
        return self._call(system, payload, None)

    def generate_structured(self, system: str, payload: str, schema: type[Schema]) -> Schema:
        completion = self._call(system, payload, schema.model_json_schema())
        try:
            return schema.model_validate_json(completion.text)
        except ValidationError as exc:
            raise ProviderError(f"model returned invalid {schema.__name__} output") from exc

    def _call(self, system: str, payload: str, schema: dict[str, Any] | None) -> Completion:
        settings = self.settings
        provider = settings.llm_provider
        observability.llm_calls.labels(provider=provider, operation="structured" if schema else "text").inc()
        if provider == "fake":
            canned = {
                "Draft": {"answer": "Offline fixture output.", "citations": [], "confidence": 0, "caveats": []},
                "Verification": {"supported": False, "reason": "The offline fixture cannot judge evidence."},
            }
            if schema and schema.get("title") not in canned:
                raise ProviderError("the offline fixture does not perform this model operation")
            return Completion(json.dumps(canned[schema["title"]]) if schema else "Offline fixture output.")
        if schema:
            system += "\nReturn only JSON matching this schema: " + json.dumps(schema, ensure_ascii=False)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": payload}]
        if provider == "huggingface":
            decoding_schema = schema
            if settings.llm_structured_mode == "prompt":
                decoding_schema = None
            elif schema and settings.llm_structured_mode == "json_object":
                decoding_schema = {"type": "object"}
            try:
                completion = generate_local(settings.llm_model, messages, settings.llm_max_tokens, decoding_schema)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise ProviderError("local model could not complete the request") from exc
        else:
            completion = self._http(messages, schema)
        for kind, value in completion.usage.items():
            self.usage[kind] = self.usage.get(kind, 0) + value
            observability.tokens.labels(kind=kind).inc(value)
        return completion

    def _http(self, messages: list[dict[str, str]], schema: dict[str, Any] | None) -> Completion:
        settings = self.settings
        mode = settings.llm_structured_mode
        base = settings.llm_base_url.rstrip("/")
        headers = {}
        if api_key := settings.llm_api_key.get_secret_value():
            headers["Authorization"] = f"Bearer {api_key}"
        body: dict[str, Any] = {"model": settings.llm_model, "messages": messages, "stream": False}
        if settings.llm_provider == "ollama":
            url = (base or "http://127.0.0.1:11434") + "/api/chat"
            body["options"] = {"temperature": 0, "num_predict": settings.llm_max_tokens}
            if schema and mode != "prompt":
                body["format"] = schema if mode == "json_schema" else "json"
        else:
            url = (base or "https://api.openai.com/v1") + "/chat/completions"
            body.update(temperature=0, max_tokens=settings.llm_max_tokens)
            if schema and mode == "json_schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": schema["title"], "schema": schema,
                }}
            elif schema and mode == "json_object":
                body["response_format"] = {"type": "json_object"}
        try:
            response = httpx.post(url, json=body, headers=headers, timeout=settings.llm_timeout_seconds)
            response.raise_for_status()
            data = response.json()
            if settings.llm_provider == "ollama":
                content = data["message"]["content"]
                counts = {"input": data.get("prompt_eval_count"), "output": data.get("eval_count")}
            else:
                content = data["choices"][0]["message"]["content"]
                usage = data.get("usage") or {}
                counts = {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens")}
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty completion")
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderError("model endpoint failed or returned an invalid response") from exc
        return Completion(content, {kind: count for kind, count in counts.items()
                                    if isinstance(count, int) and count >= 0})


@lru_cache(maxsize=2)
def local_model(name: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ProviderError("install erdic[llm] for transformers inference") from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name).to(device).eval()


@lru_cache(maxsize=2)
def local_token_enforcer(name: str):
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
    )

    tokenizer, _ = local_model(name)
    return build_token_enforcer_tokenizer_data(tokenizer)


def generate_local(
    name: str, messages: list[dict[str, str]], max_tokens: int, decoding_schema: dict[str, Any] | None = None,
) -> Completion:
    import torch

    tokenizer, model = local_model(name)
    with torch.inference_mode():
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n\n".join(message["content"] for message in messages)
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=not bool(tokenizer.chat_template)).to(model.device)
        count = inputs.input_ids.shape[-1]
        options = {}
        if decoding_schema is not None:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            options["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(
                local_token_enforcer(name), JsonSchemaParser(decoding_schema),
            )
        output = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **options)[0][count:]
        return Completion(tokenizer.decode(output, skip_special_tokens=True), {"input": count, "output": len(output)})
