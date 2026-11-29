import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

from erdic.core import observability
from erdic.core.errors import ErdicError

log = logging.getLogger(__name__)


def error_response(status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    observability.errors.labels(code=code).inc()
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details,
                           "request_id": observability.request_id.get()}},
    )


def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    log.error("unhandled request error type=%s", type(exc).__name__)
    if request.app.state.settings.env == "local" and request.app.state.settings.debug:
        return error_response(500, "internal_error", "unexpected server error", {"type": type(exc).__name__})
    return error_response(500, "internal_error", "unexpected server error")


def register_errors(app: FastAPI) -> None:
    @app.exception_handler(ErdicError)
    async def domain(request: Request, exc: ErdicError) -> JSONResponse:
        return error_response(exc.status, exc.code, str(exc), exc.details)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(item["loc"]), "message": item["msg"], "type": item["type"]} for item in exc.errors()]
        return error_response(422, "validation_error", "request validation failed", errors)

    @app.exception_handler(HTTPException)
    async def framework(request: Request, exc: HTTPException) -> JSONResponse:
        reason = HTTPStatus(exc.status_code).phrase
        response = error_response(exc.status_code, reason.lower().replace(" ", "_"), reason)
        if exc.headers:
            response.headers.update(exc.headers)
        return response
