import argparse
import json
from uuid import uuid4

import httpx

from erdic.core.config import get_settings


def run(mode: str) -> None:
    parser = argparse.ArgumentParser(description=f"Verify ERDIC {mode} over real HTTP")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key")
    args = parser.parse_args()
    keys = get_settings().keys
    key = args.api_key or (keys[0] if keys else "erdic-local-demo")
    with httpx.Client(base_url=args.url, headers={"X-API-Key": key}, timeout=120) as client:
        client.get("/api/v1/health").raise_for_status()
        ready = client.get("/api/v1/ready").raise_for_status().json()
        marker = uuid4().hex
        content = (
            f"# Contract {marker}\n\n## Termination\n\n"
            "Either party may terminate the vendor agreement with 60 calendar days of written notice."
        ).encode()
        files = {"file": (f"vendor-{marker}.md", content, "text/markdown")}
        uploaded = client.post("/api/v1/documents/upload", files=files).raise_for_status()
        id = uploaded.json()["document"]["id"]
        if uploaded.status_code != 201:
            raise RuntimeError("unique fixture was not accepted")
        base = f"/api/v1/documents/{id}"
        try:
            duplicate = client.post("/api/v1/documents/upload", files=files).raise_for_status()
            assert duplicate.status_code == 200 and duplicate.json()["duplicate"]
            parsed = client.post(f"{base}/parse").raise_for_status().json()
            assert parsed["status"] == "CHUNKED"
            embedded = client.post(f"{base}/embed").raise_for_status().json()
            assert embedded["status"] == "READY"
            chunks = client.get(f"{base}/chunks").raise_for_status().json()
            assert chunks["items"][0]["section"].endswith("Termination")
            result = {"pgvector": ready["checks"]["pgvector"], "document_status": embedded["status"],
                      "chunks": chunks["total"]}
            if mode == "hybrid":
                question = "What written notice is required to terminate the vendor agreement?"
                filters = {"document_ids": [id]}
                for strategy in ("dense", "bm25", "hybrid"):
                    response = client.post("/api/v1/search", json={
                        "query": question, "retriever": strategy, "filters": filters, "persist": True,
                    }).raise_for_status().json()
                    assert response["hits"][0]["document_id"] == id and response["query_id"]
                    assert response["hits"][0]["scores"]
                    result[strategy] = response["stages"]
                for path in ("ask", "query"):
                    response = client.post(f"/api/v1/{path}", json={
                        "question": question, "filters": filters,
                    }).raise_for_status().json()
                    assert response["query_id"] and (response["citations"] or response["refused"])
                    result[path] = {"refused": response["refused"], "citations": len(response["citations"]),
                                    "retries": response["retry_count"]}
            print(json.dumps(result, indent=2))
        finally:
            client.delete(base).raise_for_status()
