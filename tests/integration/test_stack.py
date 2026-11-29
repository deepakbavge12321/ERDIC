import json
from uuid import UUID, uuid4

import httpx
import pytest
from alembic import command
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.schema import CreateSchema, DropSchema

from erdic.cli import migrate, migration_config
from erdic.core.config import Settings, postgres_url
from erdic.db.models import Answer, ChunkTerm, DocumentChunk, Query, RetrievalResult
from erdic.db.session import session_scope
from erdic.main import create_app
from tests.conftest import TEST_DATABASE

pytestmark = pytest.mark.db


@pytest.fixture(scope="module")
def database():
    settings = Settings(_env_file=None)
    base = postgres_url(TEST_DATABASE or settings.test_database_url.get_secret_value())
    if not (base.database or "").endswith("_test"):
        pytest.fail("ERDIC_TEST_DATABASE_URL must point to a disposable database ending in _test")
    admin = create_engine(base, connect_args={"connect_timeout": 10})
    schema = f"erdic_test_{uuid4().hex}"
    try:
        with admin.begin() as conn:
            if not conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")):
                pytest.skip("pgvector missing; run make db-setup or docker compose up -d db")
            conn.execute(CreateSchema(schema))
    except OperationalError:
        if TEST_DATABASE:
            pytest.fail("explicit ERDIC_TEST_DATABASE_URL is unreachable")
        pytest.skip("PostgreSQL unavailable; start Compose db and set ERDIC_TEST_DATABASE_URL to port 5433")
    url = base.update_query_dict({"options": f"-csearch_path={schema},public"})
    engine = create_engine(url)
    try:
        migrate(engine)
        yield engine, url.render_as_string(hide_password=False)
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        admin.dispose()


@pytest.fixture
def api(database, tmp_path):
    _, url = database
    settings = Settings(_env_file=None, database_url=SecretStr(url), api_keys=SecretStr("testing"), upload_dir=tmp_path)
    app = create_app(settings)
    with TestClient(app, headers={"X-API-Key": "testing"}) as client:
        yield client
    app.state.engine.dispose()


def upload(api, title, raw, mime):
    result = api.post("/api/v1/documents/upload", files={"file": (title, raw, mime)})
    assert result.status_code == 201, result.text
    return result.json()["document"]


def ingest(api, name, content):
    doc = upload(api, name, content.encode(), "text/markdown")
    result = api.post(f"/api/v1/documents/{doc['id']}/ingest")
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "READY"
    return doc


def test_schema_matches_migrations(database):
    engine, _ = database
    with engine.begin() as conn:
        config = migration_config()
        config.attributes["connection"] = conn
        command.check(config)
        for name in ("ix_document_chunks_embedding_hnsw", "ix_document_chunks_english"):
            assert conn.scalar(text("SELECT to_regclass(:name)"), {"name": name})


def test_upload_parse_replace_reembed_and_cascade(api, database):
    assert api.get("/api/v1/ready").json()["checks"]["pgvector"]
    payload = b"# Access\n\n## Requests\n\nOpen an access request.\n\n## Approval\n\nAsk the owner."
    doc = upload(api, "policy.md", payload, "text/markdown")
    id = doc["id"]
    base = f"/api/v1/documents/{id}"
    assert doc["status"] == "PENDING"
    duplicate = api.post("/api/v1/documents/upload", files={"file": ("new-name.md", payload, "text/markdown")})
    assert duplicate.status_code == 200 and duplicate.json()["document"]["id"] == id
    assert api.post(f"{base}/embed").status_code == 409
    assert api.post(f"{base}/parse").json()["status"] == "CHUNKED"
    assert api.post(f"{base}/parse").status_code == 409
    initial = api.get(f"{base}/chunks").json()["items"]
    assert [row["section"] for row in initial] == ["Access > Requests", "Access > Approval"]
    with session_scope(database[0]) as session:
        assert session.scalars(select(ChunkTerm).where(ChunkTerm.chunk_id == UUID(initial[0]["id"]))).all()
    assert api.post(f"{base}/parse?replace=true").status_code == 200
    assert api.post(f"{base}/embed").json()["status"] == "READY"
    assert api.post(f"{base}/embed?replace=true").json()["status"] == "READY"
    final = api.get(f"{base}/chunks").json()["items"]
    assert final[0]["id"] != initial[0]["id"]
    assert api.get("/api/v1/documents", params={"status": "READY"}).json()["total"] >= 1
    assert api.delete(base).status_code == 204
    assert api.get(base).status_code == 404
    with session_scope(database[0]) as session:
        assert session.get(DocumentChunk, UUID(final[0]["id"])) is None
        assert session.scalars(select(ChunkTerm).where(ChunkTerm.chunk_id.in_([
            UUID(row["id"]) for row in [*initial, *final]
        ]))).all() == []


def test_hybrid_dense_bm25_filters_and_audit(api, database):
    legal = ingest(api, "vendor.md", "# Vendor\n\n## Termination\n\n"
                   "Either party may terminate the agreement with 60 calendar days of written notice.")
    other = ingest(api, "finance.md", "# Finance\n\nA finance director signs purchase orders.")
    ids = [legal["id"], other["id"]]
    question = "terminating agreements notice"
    filters = {"document_ids": ids, "document_metadata": {"chunking": {"tokenizer": "heuristic"}}}
    output = api.post("/api/v1/search", json={"query": question, "filters": filters, "persist": True})
    assert output.status_code == 200, output.text
    data = output.json()
    assert data["searchable_chunks"] == 2
    assert data["hits"][0]["document_title"] == "vendor.md"
    assert set(data["hits"][0]["scores"]) == {"dense", "bm25", "rrf"}
    assert data["hits"][0]["citation_label"] == "vendor.md · Vendor > Termination"
    dense = api.post("/api/v1/search", json={
        "query": data["hits"][0]["content"], "retriever": "dense", "filters": filters, "min_similarity": 0.99,
    }).json()
    assert len(dense["hits"]) == 1 and dense["hits"][0]["similarity"] == pytest.approx(1.0)
    terms = api.post("/api/v1/search", json={"query": question, "retriever": "bm25", "filters": filters}).json()
    duplicate = api.post("/api/v1/search", json={"query": question + " notice", "retriever": "bm25", "filters": filters}).json()
    assert len(terms["hits"]) == 1 and terms["hits"][0]["similarity"] is None
    assert terms["hits"][0]["score"] == duplicate["hits"][0]["score"] > 0
    assert api.post("/api/v1/search", json={"query": question, "retriever": "bm25",
                                           "min_similarity": 0.1}).status_code == 422
    assert api.post("/api/v1/search", json={"query": question, "top_k": 201}).status_code == 422
    assert api.delete(f"/api/v1/documents/{legal['id']}").status_code == 204
    with session_scope(database[0]) as session:
        query = session.get(Query, UUID(data["query_id"]))
        assert query.meta["retrieval"][0]["fusion"]["rrf_k"] == 60
        row = session.scalar(select(RetrievalResult).where(
            RetrievalResult.query_id == query.id, RetrievalResult.document_title == "vendor.md",
        ))
        assert row.chunk_id is None and row.rank == 1 and row.scores["bm25"] > 0
    assert api.delete(f"/api/v1/documents/{other['id']}").status_code == 204


def test_ask_and_agent_return_honest_offline_refusal(api, database):
    doc = ingest(api, "sla.md", "# SLA\n\nThe uptime target is 99.9 percent.")
    body = {"question": "What is the uptime target?", "filters": {"document_ids": [doc["id"]]}}
    for endpoint in ("ask", "query"):
        result = api.post(f"/api/v1/{endpoint}", json=body)
        assert result.status_code == 200, result.text
        data = result.json()
        assert data["refused"] and data["citations"] == [] and data["query_id"]
        assert data["retry_count"] == (2 if endpoint == "query" else 0)
        with session_scope(database[0]) as session:
            row = session.scalar(select(Answer).where(Answer.query_id == UUID(data["query_id"])))
            assert row.meta["refused"] and row.meta["prompt_version"] == "generate_answer:v3"
    assert api.delete(f"/api/v1/documents/{doc['id']}").status_code == 204


def test_agent_returns_verified_citations_via_provider_contract(api, database, monkeypatch):
    doc = ingest(api, "agreement.md", "# Agreement\n\n## Notice\n\n"
                 "Terminate the agreement with 60 calendar days of written notice.")
    api.app.state.settings = api.app.state.settings.model_copy(update={
        "llm_provider": "openai", "llm_model": "fixture-model", "llm_base_url": "http://fixture.invalid/v1",
    })

    def provider(url, **kwargs):
        assert url == "http://fixture.invalid/v1/chat/completions"
        body = kwargs["json"]
        name = body["response_format"]["json_schema"]["name"]
        if name == "Classification":
            content = {"query_type": "temporal"}
        elif name == "Draft":
            evidence = json.loads(body["messages"][-1]["content"])["evidence"][0]
            content = {"answer": "Give 60 calendar days of written notice [1].",
                       "citations": [{"chunk_id": evidence["chunk_id"], "quote": evidence["text"]}],
                       "confidence": 0.9, "caveats": [], "refused": False}
        else:
            assert name == "Verification"
            content = {"supported": True, "reason": "The quoted provision states the notice period."}
        return httpx.Response(
            200, request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": json.dumps(content)}}],
                  "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
        )

    monkeypatch.setattr(httpx, "post", provider)
    res = api.post("/api/v1/query", json={
        "question": "What is the notice period for the agreement?", "filters": {"document_ids": [doc["id"]]},
    })
    assert res.status_code == 200, res.text
    body = res.json()
    assert not body["refused"] and body["workflow"]["verification_verdict"] == "supported"
    assert body["citations"][0]["quote"] == "Terminate the agreement with 60 calendar days of written notice."
    assert body["token_usage"] == {"input": 21, "output": 9}
    with session_scope(database[0]) as session:
        row = session.scalar(select(Answer).where(Answer.query_id == UUID(body["query_id"])))
        assert row.citations[0]["document_title"] == "agreement.md"
    assert api.delete(f"/api/v1/documents/{doc['id']}").status_code == 204
