import logging
import re
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import Response

from erdic.api.errors import register_errors, unexpected_error
from erdic.api.routes import documents, protected, public
from erdic.core import observability
from erdic.core.config import Settings, get_settings, postgres_url
from erdic.db.session import engine_for
from erdic.embeddings.providers import Embeddings, build_embeddings

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, embeddings: Embeddings | None = None) -> FastAPI:
    settings = settings or get_settings()
    local = settings.env == "local"
    app = FastAPI(
        title="ERDIC", version="0.1.0",
        docs_url="/docs" if local else None, redoc_url="/redoc" if local else None,
        openapi_url="/openapi.json" if local else None,
    )
    app.state.settings = settings
    app.state.engine = engine_for(settings.database_url.get_secret_value())
    app.state.embeddings = embeddings or build_embeddings(settings)
    password = postgres_url(settings.database_url.get_secret_value()).password or ""
    observability.configure_logging([*settings.keys, settings.llm_api_key.get_secret_value(), password])
    register_errors(app)
    for router in (public, documents, protected):
        app.include_router(router)

    @app.middleware("http")
    async def observe(request: Request, call_next) -> Response:
        proposed = request.headers.get("X-Request-ID", "")
        identifier = proposed if re.fullmatch(r"[a-zA-Z0-9-]{1,64}", proposed) else uuid4().hex
        token = observability.request_id.set(identifier)
        start = perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception as exc:
                response = unexpected_error(request, exc)
            route = getattr(request.scope.get("route"), "path", "unmatched")
            response.headers["X-Request-ID"] = identifier
            observability.requests.labels(method=request.method, route=route, status=response.status_code).inc()
            observability.latency.labels(route=route).observe(perf_counter() - start)
            log.info("%s %s %s", request.method, route, response.status_code)
            return response
        finally:
            observability.request_id.reset(token)

    if settings.origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.origins,
                           allow_methods=["GET", "POST", "DELETE"], allow_headers=["X-API-Key", "Content-Type"],
                           expose_headers=["X-Request-ID"])
    return app


app = create_app()
