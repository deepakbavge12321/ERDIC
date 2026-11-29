from typing import Any


class ErdicError(Exception):
    def __init__(
        self, code: str, message: str, status: int = 400, details: Any = None,
    ) -> None:
        super().__init__(message)
        self.code, self.status, self.details = code, status, details


class ProviderError(ErdicError):
    def __init__(self, message: str) -> None:
        super().__init__("provider_error", message, 502)
