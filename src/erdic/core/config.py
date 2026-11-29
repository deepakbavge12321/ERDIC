from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url

EMBEDDING_DIMENSIONS = 1024
MAX_PAGE_SIZE = 200


def postgres_url(value: str) -> URL:
    value = value.replace("postgres://", "postgresql://", 1) if value.startswith("postgres://") else value
    url = make_url(value)
    if url.drivername not in {"postgresql", "postgresql+psycopg"}:
        raise ValueError("ERDIC requires PostgreSQL using psycopg")
    return url.set(drivername="postgresql+psycopg")


def parse_list(value: str) -> list[str]:
    import json

    value = value.strip()
    values = json.loads(value) if value.startswith("[") else value.split(",")
    if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
        raise ValueError("expected a list of strings")
    return [item.strip() for item in values if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ERDIC_", env_file=".env", env_ignore_empty=True, extra="ignore",
        hide_input_in_errors=True,
    )

    env: Literal["local", "test", "staging", "production"] = "local"
    debug: bool = False
    api_keys: SecretStr = SecretStr("")
    cors_origins: str = ""
    database_url: SecretStr = SecretStr("postgresql+psycopg://erdic:erdic@127.0.0.1/erdic")
    test_database_url: SecretStr = SecretStr("postgresql+psycopg://erdic:erdic@127.0.0.1/erdic_test")
    db_admin_url: SecretStr = SecretStr("postgresql+psycopg://postgres@127.0.0.1/postgres")
    upload_dir: Path = Path("uploads")
    max_upload_bytes: int = Field(20 * 1024 * 1024, gt=0)
    tokenizer: Literal["heuristic", "tiktoken"] = "heuristic"
    chunk_size_tokens: int = Field(800, ge=8)
    chunk_overlap_tokens: int = Field(120, ge=0)
    embedding_provider: Literal["fake", "sentence_transformers"] = "fake"
    embedding_model: str = "BAAI/bge-large-en-v1.5"
    retrieval_top_k: int = Field(8, ge=1, le=MAX_PAGE_SIZE)
    retrieval_ef_search_filtered: int = Field(200, ge=1, le=1000)
    bm25_k1: float = Field(1.2, gt=0, allow_inf_nan=False)
    bm25_b: float = Field(0.75, ge=0, le=1)
    fusion_dense_weight: float = Field(0.65, ge=0, allow_inf_nan=False)
    fusion_bm25_weight: float = Field(0.35, ge=0, allow_inf_nan=False)
    fusion_rrf_k: int = Field(60, ge=1)
    fusion_candidates: int = Field(20, ge=1, le=MAX_PAGE_SIZE)
    reranker: Literal["none", "cross_encoder"] = "none"
    reranker_model: str = "BAAI/bge-reranker-base"
    llm_provider: Literal["fake", "openai", "ollama", "huggingface"] = "fake"
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_structured_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"
    llm_max_tokens: int = Field(2048, ge=32)
    llm_timeout_seconds: float = Field(120, gt=0)
    agent_max_retries: int = Field(2, ge=0, le=8)
    router_adapter_dir: Path | None = None
    mlflow_tracking_uri: str = ""
    mlflow_experiment: str = "erdic"

    @property
    def keys(self) -> list[str]:
        return parse_list(self.api_keys.get_secret_value())

    @property
    def origins(self) -> list[str]:
        return parse_list(self.cors_origins)

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":
        postgres_url(self.database_url.get_secret_value())
        if self.env != "local" and (not self.keys or self.debug or "*" in self.origins):
            raise ValueError("non-local environments require API keys, debug off, and explicit CORS")
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk overlap must be smaller than chunk size")
        if not (self.fusion_dense_weight or self.fusion_bm25_weight):
            raise ValueError("at least one fusion weight must be positive")
        if self.embedding_provider != "fake" and not self.embedding_model.strip():
            raise ValueError("set ERDIC_EMBEDDING_MODEL")
        if self.llm_provider != "fake" and not self.llm_model.strip():
            raise ValueError("set ERDIC_LLM_MODEL")
        return self


class JudgeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ERDIC_JUDGE_", env_file=".env", env_ignore_empty=True, extra="ignore",
        hide_input_in_errors=True,
    )

    provider: Literal["fake", "openai", "ollama", "huggingface"] | None = None
    model: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = None
    structured_mode: Literal["json_schema", "json_object", "prompt"] | None = None
    max_tokens: int | None = Field(None, ge=32)
    timeout_seconds: float | None = Field(None, gt=0)

    def apply(self, settings: Settings) -> Settings:
        values = {f"llm_{key}": value for key, value in self.model_dump(exclude_none=True).items()}
        if self.provider and self.provider != settings.llm_provider:
            # A provider switch must not forward the generator's endpoint or credentials.
            values.setdefault("llm_api_key", SecretStr(""))
            values.setdefault("llm_base_url", "")
            values.setdefault("llm_model", "")
        if self.base_url is not None and self.base_url != settings.llm_base_url:
            values.setdefault("llm_api_key", SecretStr(""))
        return Settings.model_validate({**settings.model_dump(), **values})


@lru_cache
def get_settings() -> Settings:
    return Settings()
