import logging
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from erdic.agents.workflow import research
from erdic.api.dependencies import DB, require_api_key
from erdic.core import observability
from erdic.core.errors import ErdicError
from erdic.db.models import Document
from erdic.db.session import check_database, session_scope
from erdic.ingestion.service import Ingestion
from erdic.ingestion.upload import register_upload, store_request
from erdic.llm.providers import Model
from erdic.repositories.base import DocumentChunkRepository, DocumentRepository
from erdic.retrieval.service import Retrieval
from erdic.schemas.research import (
    ChunkView,
    DocumentView,
    ResearchRequest,
    ResearchResponse,
    SearchRequest,
    SearchResponse,
    Status,
)
from erdic.synthesis import persist_answer, single_pass

log = logging.getLogger(__name__)
public = APIRouter(prefix="/api/v1")
documents = APIRouter(prefix="/api/v1/documents", dependencies=[Depends(require_api_key)])
protected = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


@public.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@public.get("/ready")
def ready(request: Request) -> dict[str, Any]:
    try:
        return {"status": "ready", "checks": check_database(request.app.state.engine)}
    except SQLAlchemyError as exc:
        raise ErdicError("not_ready", "PostgreSQL is unavailable", 503) from exc


@public.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(observability.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})


@documents.post(
    "/upload", status_code=201, responses={200: {"description": "Duplicate file"}},
    openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}},
    }}}}},
)
async def upload(request: Request, response: Response) -> dict[str, Any]:
    stored = await store_request(request, request.app.state.settings)
    document, duplicate = await run_in_threadpool(register_upload, request.app.state.engine, stored)
    if duplicate:
        response.status_code = 200
    return {"document": document, "duplicate": duplicate}


@documents.get("")
def list_documents(db: DB, status: Status | None = None, limit: Limit = 100, offset: Offset = 0) -> dict[str, Any]:
    repository = DocumentRepository(db)
    filters = [Document.status == status] if status else []
    rows = repository.list(*filters, limit=limit, offset=offset)
    return {"items": [DocumentView.model_validate(row) for row in rows], "total": repository.count(*filters)}


@documents.get("/{id}")
def get_document(id: UUID, db: DB) -> DocumentView:
    return DocumentView.model_validate(DocumentRepository(db).get_or_raise(id))


@documents.post("/{id}/parse")
def parse_document(id: UUID, db: DB, request: Request, replace: bool = False) -> DocumentView:
    return process(id, db, request, replace, "parse")


@documents.post("/{id}/embed")
def embed_document(id: UUID, db: DB, request: Request, replace: bool = False) -> DocumentView:
    return process(id, db, request, replace, "embed")


@documents.post("/{id}/ingest")
def ingest_document(id: UUID, db: DB, request: Request, replace: bool = False) -> DocumentView:
    return process(id, db, request, replace, "ingest")


def process(id: UUID, db: DB, request: Request, replace: bool, stage: Literal["parse", "embed", "ingest"]) -> DocumentView:
    service = Ingestion(db, request.app.state.settings, request.app.state.embeddings)
    document = getattr(service, stage)(id, replace=replace)
    return DocumentView.model_validate(document)


@documents.get("/{id}/chunks")
def get_chunks(id: UUID, db: DB, limit: Limit = 100, offset: Offset = 0) -> dict[str, Any]:
    DocumentRepository(db).get_or_raise(id)
    chunks = DocumentChunkRepository(db)
    return {
        "items": [ChunkView.model_validate(row) for row in chunks.for_document(id, limit=limit, offset=offset)],
        "total": chunks.count_for_document(id),
    }


@documents.delete("/{id}", status_code=204)
def delete_document(id: UUID, request: Request) -> Response:
    with session_scope(request.app.state.engine) as db:
        repository = DocumentRepository(db)
        document = repository.get_or_raise(id, lock=True)
        path = request.app.state.settings.upload_dir / document.storage_key
        repository.delete(document)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        log.warning("could not remove bytes for deleted document %s", id)
    return Response(status_code=204)


@protected.post("/search")
def search(body: SearchRequest, request: Request, db: DB) -> SearchResponse:
    return Retrieval(db, request.app.state.settings, request.app.state.embeddings).search(body)


@protected.post("/ask")
def ask(body: ResearchRequest, request: Request, db: DB) -> ResearchResponse:
    return answer(body, request, db, agentic=False)


@protected.post("/query")
def query(body: ResearchRequest, request: Request, db: DB) -> ResearchResponse:
    return answer(body, request, db, agentic=True)


def answer(body: ResearchRequest, request: Request, db: DB, *, agentic: bool) -> ResearchResponse:
    settings = request.app.state.settings
    retrieval = Retrieval(db, settings, request.app.state.embeddings)
    model = Model(settings)
    if agentic:
        result, searches = research(body, retrieval, model, settings)
    else:
        result, searches = single_pass(body, retrieval, model)
    result.query_id = persist_answer(db, body, result, searches)
    return result
