# HTTP API

Base path `/api/v1`. The live OpenAPI specification is available at `/openapi.json` and the interactive UI at `/docs` when `ERDIC_ENV=local`. Content routes require the `X-API-Key` header.

## Status and documents

| Route | Request and response |
|---|---|
| `GET /health` | `{"status":"ok"}`. |
| `GET /ready` | `status` and `checks` with database status and installed pgvector version. Returns 503 for unavailable dependencies. |
| `GET /metrics` | Prometheus text exposition. |
| `POST /documents/upload` | Multipart part `file`. Returns `document` and `duplicate`. New files return 201 and identical bytes return 200. |
| `GET /documents` | Optional `status`, `limit` and `offset`. Returns `items` and `total`. |
| `GET /documents/{id}` | Document ID, title, status, media type, size, page count, timestamps, and metadata. |
| `POST /documents/{id}/parse` | Parse and index. `replace=true` permits re-chunking. Returns the document. |
| `POST /documents/{id}/embed` | Embed missing vectors. `replace=true` permits re-embedding. Returns the document. |
| `POST /documents/{id}/ingest` | Parse and embed in one transaction. `replace=true` replaces an existing chunk set. |
| `GET /documents/{id}/chunks` | Paginated `items` in reading order and `total`. `limit` is 1–200 and `offset` starts at zero. |
| `DELETE /documents/{id}` | Deletes the document and chunks. Returns 204 with an empty body. |

## Search and answers

```bash
curl -sS http://127.0.0.1:8000/api/v1/search \
  -H 'X-API-Key: erdic-local-demo' -H 'Content-Type: application/json' \
  -d '{"query":"How much written notice is needed to terminate the vendor agreement?","retriever":"hybrid","persist":true}'
```

`POST /search` accepts `query`, `retriever` (`hybrid`, `dense`, or `bm25`), optional `top_k` (1–200), `min_similarity` for searches with a dense leg, `persist`, optional `filters`, and optional `fusion`. Filters accept `document_ids`, `statuses`, `document_metadata`, `chunk_metadata`, and `page_number`. The default status is READY. A null `statuses` widens the search to all statuses. Fusion accepts `dense_weight`, `bm25_weight`, `rrf_k`, and `candidates`.

The response includes ranked `hits` with source provenance, similarity/distance where available, raw stage `scores` and `ranks`, and a `citation_label`. It also includes the retriever, available chunk count, stage counts, timings, effective fusion settings, and the audit `query_id` when persisted.

```bash
curl -sS http://127.0.0.1:8000/api/v1/query \
  -H 'X-API-Key: erdic-local-demo' -H 'Content-Type: application/json' \
  -d '{"question":"Who must approve a $40,000 purchase?","top_k":8}'
```

`POST /ask` uses one retrieval and generation pass with inline citation validation. `POST /query` also routes, decomposes, runs tools, verifies semantic support, and retries. Both take `question`, optional `top_k`, and optional `filters`. The response contains `final_answer`, `citations`, `confidence`, `caveats`, `refused`, `evidence`, `workflow`, `tool_results`, `token_usage`, `prompt_version`, `retry_count`, `duration_ms`, and `query_id`. A refusal is a successful HTTP response with an empty citation list. Confidence is model-reported.

## Errors

```json
{"error":{"code":"not_found","message":"Document missing","details":{"id":"…"},"request_id":"…"}}
```

Clients can branch on `error.code`. The response carries the same request ID in `X-Request-ID`. An unsupported upload format returns 415, oversized uploads return 413, and invalid state transitions return 409. Validation failures return 422. Missing or invalid API keys return 401.
