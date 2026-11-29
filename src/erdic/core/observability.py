import json
import logging
import re
from contextvars import ContextVar

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
registry = CollectorRegistry()
requests = Counter("erdic_requests", "HTTP requests", ["method", "route", "status"], registry=registry)
latency = Histogram("erdic_request_duration_seconds", "HTTP latency", ["route"], registry=registry)
errors = Counter("erdic_errors", "HTTP errors", ["code"], registry=registry)
retrievals = Counter("erdic_retrievals", "Retrieval calls", ["strategy"], registry=registry)
llm_calls = Counter("erdic_llm_calls", "LLM requests", ["provider", "operation"], registry=registry)
tokens = Counter("erdic_llm_tokens", "Reported LLM tokens", ["kind"], registry=registry)
workflows = Counter("erdic_workflows", "Research outcomes", ["outcome"], registry=registry)
retries = Counter("erdic_retries", "Research retries", ["kind"], registry=registry)
evaluation = Gauge("erdic_evaluation_score", "Latest in-process evaluation", ["config", "metric"], registry=registry)


class JsonFormatter(logging.Formatter):
    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self.secrets = sorted(filter(None, secrets), key=len, reverse=True)

    def format(self, record: logging.LogRecord) -> str:
        message = record.getMessage()
        identifier = request_id.get()
        for secret in self.secrets:
            message = message.replace(secret, "[redacted]")
            if identifier:
                identifier = identifier.replace(secret, "[redacted]")
        message = re.sub(r"(?i)(://[^:/\s]+:)[^@\s]+@", r"\1[redacted]@", message)
        message = re.sub(
            r"(?i)\b(authorization|password|api[_-]key|token)(\s*[:=]\s*)(?:bearer\s+)?[^\s,;]+",
            r"\1\2[redacted]", message,
        )
        return json.dumps({
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
            "request_id": identifier,
        })


def configure_logging(secrets: list[str]) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter(secrets))
    logger = logging.getLogger("erdic")
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
