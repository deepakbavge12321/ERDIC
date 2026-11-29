import logging
from uuid import uuid4

from fastapi.testclient import TestClient
from pydantic import SecretStr

from erdic.core.config import Settings
from erdic.core.observability import JsonFormatter
from erdic.main import create_app


def test_every_content_route_requires_authentication():
    app = create_app(Settings(_env_file=None, api_keys=SecretStr("configured-key")))
    public = {"/api/v1/health", "/api/v1/ready", "/api/v1/metrics"}
    with TestClient(app) as client:
        for path, operations in app.openapi()["paths"].items():
            if path in public:
                continue
            for method, spec in operations.items():
                assert spec["security"] == [{"APIKeyHeader": []}]
                response = client.request(method.upper(), path.replace("{id}", str(uuid4())))
                assert response.status_code == 401
                assert response.json()["error"]["request_id"] == response.headers["X-Request-ID"]
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/metrics").status_code == 200


def test_framework_errors_and_missing_keys():
    with TestClient(create_app(Settings(_env_file=None))) as client:
        response = client.get("/missing", headers={"X-Request-ID": "demo-123"})
        assert response.status_code == 404
        assert response.json()["error"]["request_id"] == "demo-123"
        assert client.get("/api/v1/documents", headers={"X-API-Key": "any"}).status_code == 401


def test_upload_rejects_invalid_content_before_touching_database(tmp_path):
    settings = Settings(_env_file=None, upload_dir=tmp_path, max_upload_bytes=8, api_keys=SecretStr("dev"))
    with TestClient(create_app(settings), headers={"X-API-Key": "dev"}) as client:
        for name, body, expected in (
            ("bad.pdf", b"pseudo", 422), ("bad.txt", b"a\x00b", 422),
            ("bad.txt", b"\xf0\x80", 422), ("big.txt", b"123456789", 413), ("bad.exe", b"123", 415),
        ):
            assert client.post("/api/v1/documents/upload", files={"file": (name, body)}).status_code == expected
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


def test_log_redaction():
    formatter = JsonFormatter(["custom-value"])
    record = logging.LogRecord(
        "erdic", logging.INFO, __file__, 0,
        "postgres://user:another-secret@db key=custom-value Authorization: Bearer token-value", (), None,
    )
    result = formatter.format(record)
    for secret in ("another-secret", "custom-value", "token-value"):
        assert secret not in result
