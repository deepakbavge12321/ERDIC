# Enterprise Research & Decision Intelligence Copilot

ERDIC searches enterprise documents and produces answers backed by verbatim citations. LangGraph orchestrates classification, decomposition, hybrid retrieval, reranking, and evidence verification. LangChain prompt chains handle the structured model calls. If the checks fail, the workflow retries within a fixed budget and then refuses.

The benchmark pairs a dense-only, single-pass baseline with the full workflow over **56 evidence-annotated questions**. It records per-question outcomes, retrieval evidence, citation correctness, refusal behavior, latency, and whether repeated runs return the same answers and evidence.

## Quick start

With Docker Engine and Docker Compose 2.24 or later:

```bash
docker compose up --build -d --wait
docker compose ps
curl http://127.0.0.1:8000/api/v1/ready
```

| Service | Local address |
|---|---|
| API and OpenAPI | [localhost:8000/docs](http://127.0.0.1:8000/docs) |
| Streamlit | [localhost:8501](http://127.0.0.1:8501) |
| MLflow | [localhost:5001](http://127.0.0.1:5001) |
| PostgreSQL 17 with pgvector | `127.0.0.1:5433` |

Run the HTTP smoke tests and reproduce the offline benchmark using the API container:

```bash
docker compose exec api python scripts/verify_ingestion.py
docker compose exec api python scripts/verify_hybrid.py
docker compose exec api python -m evaluation.run --repeat 2
docker compose cp api:/app/artifacts/evaluation ./artifacts/
```

Upload and ingest a file from [the sample corpus](src/erdic/evaluation/data/corpus/) in the **Documents** page, then search for its policy in **Retrieval Inspector**. The fake providers exercise ingestion, retrieval, audit records, and refusal paths offline. **Research Chat requires a real generation model to produce a cited answer.**

`make docker-up`, `make docker-logs`, and `make docker-down` wrap Compose. PostgreSQL, uploads, and MLflow runs persist in named volumes.
If a host port is in use, set `ERDIC_API_PORT`, `ERDIC_UI_PORT`, `ERDIC_DB_PORT`, or `ERDIC_MLFLOW_PORT` before starting Compose.

### Local Python

Python 3.11 is the container and CI runtime. Python 3.12 and 3.13 are permitted for the base install. Availability of optional ML wheels varies by operating system. Use PostgreSQL 17 with pgvector and run the following from the repository root:

```bash
make dev
make db-setup
make migrate
make dbcheck
make check
make serve
```

On macOS, `brew install postgresql@17 pgvector` and `make db-start` start PostgreSQL. Edit [.env.example](.env.example) values in your local `.env` to match your database. With the Compose `db` service, use port `5433` in both app and test URLs and skip `make db-setup`. See [development setup](docs/development.md) for PowerShell, PostgreSQL administration, Streamlit, and tests.

### Real models

Install the local encoders with `python -m pip install -e '.[embeddings]'`. For Ollama, start an Ollama server and pull a model, then set the following before starting the API or evaluation:

```bash
ollama pull qwen2.5:7b-instruct
export ERDIC_LLM_PROVIDER=ollama ERDIC_LLM_MODEL=qwen2.5:7b-instruct
export ERDIC_LLM_MAX_TOKENS=2048
export ERDIC_EMBEDDING_PROVIDER=sentence_transformers ERDIC_RERANKER=cross_encoder
```

With Compose, set `ERDIC_API_EXTRAS=embeddings` before building and `ERDIC_LLM_BASE_URL=http://host.docker.internal:11434` to reach host Ollama. Use `embeddings,llm` to include in-process Transformers inference. Ollama, OpenAI-compatible endpoints, and local Transformers all use the same validated structured-output contract.

## Evaluation and router training

```bash
python -m evaluation.run --repeat 2
python -m pip install -e '.[training]'
python scripts/train_router.py
python scripts/evaluate_router.py
```

The [golden set](src/erdic/evaluation/data/golden.json) covers eight question types, including multi-document reasoning, calculations, and unanswerable questions. Each answerable item includes a reference answer and the exact supporting excerpts. The runner writes JSON, CSV, and Markdown with scores for retrieval, answer correctness, and groundedness, including measured counts and reasons for unavailable metrics. Optional `judges` and `tracking` extras enable [RAGAS, DeepEval, and MLflow](docs/evaluation.md#external-judges-and-mlflow).

The [router dataset](src/erdic/training/data/) includes 1,200 generated training examples across ten intents, separate generated validation and test templates, and 100 hand-authored held-out questions. The trainer supports Hugging Face Transformers with PEFT LoRA and 4-bit NF4 QLoRA on supported bitsandbytes devices. [Training and evaluation details](docs/fine-tuning.md).

**Benchmark provenance.** The original README reported real-model RAG and adapter scores. The original datasets, adapters, and result files were absent from Git history. This checkout contains independently authored replacement fixtures. See [evaluation evidence and historical claims](docs/evaluation.md#historical-claims) and the [restoration audit](docs/restoration.md).

## API

Content routes require `X-API-Key`. Set your local key in `ERDIC_API_KEYS`. The Compose default `erdic-local-demo` is a development value.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Liveness |
| GET | `/api/v1/ready` | PostgreSQL and pgvector readiness |
| GET | `/api/v1/metrics` | Prometheus metrics |
| POST | `/api/v1/documents/upload` | Upload PDF, UTF-8 text, or Markdown |
| GET | `/api/v1/documents`, `/api/v1/documents/{id}` | List or inspect documents |
| POST | `/api/v1/documents/{id}/parse`, `/embed`, `/ingest` | Parse, embed, or run the whole ingestion chain |
| GET | `/api/v1/documents/{id}/chunks` | Inspect chunks and provenance |
| DELETE | `/api/v1/documents/{id}` | Delete document bytes and chunks |
| POST | `/api/v1/search` | Dense, BM25, or hybrid retrieval |
| POST | `/api/v1/ask` | Single-pass generation and citation validation |
| POST | `/api/v1/query` | Full research workflow with evidence verification |

## Repository

| Path | Contents |
|---|---|
| [`src/erdic`](src/erdic/) | FastAPI, configuration, persistence, ingestion, embeddings, retrieval, LangGraph, synthesis, providers, evaluation, and training |
| [`migrations`](migrations/) | Alembic revisions for pgvector and the research schema |
| [`frontend`](frontend/) | Streamlit chat, documents, retrieval inspector, and dashboard |
| [`evaluation`](evaluation/) | Checkout entry point for the benchmark |
| [`tests`](tests/) | Isolated unit tests and PostgreSQL integration tests |
| [`scripts`](scripts/) | Live-stack checks and training/evaluation entry points |

- [Architecture and trade-offs](docs/architecture.md)
- [API contract](docs/api.md)
- [Evaluation protocol](docs/evaluation.md)
- [Query-router fine-tuning](docs/fine-tuning.md)
- [Development and testing](docs/development.md)
