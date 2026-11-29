# Development

## Local setup

```bash
make dev
make db-setup
make migrate
make dbcheck
make check
make serve
```

`make db-setup` uses `ERDIC_DB_ADMIN_URL` to create the app login and the app/test databases if needed, then installs pgvector as an administrator. `make migrate` uses `ERDIC_DATABASE_URL` and runs Alembic against the app database. Schema changes use `make migration m="describe the change"`. `erdic config` displays redacted settings.

PowerShell on Windows, using the Compose database:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev,frontend]'
Copy-Item .env.example .env
docker compose up -d --wait db
$env:ERDIC_DATABASE_URL = 'postgresql+psycopg://erdic:erdic@127.0.0.1:5433/erdic'
$env:ERDIC_TEST_DATABASE_URL = 'postgresql+psycopg://erdic:erdic@127.0.0.1:5433/erdic_test'
.\.venv\Scripts\erdic.exe initdb
.\.venv\Scripts\erdic.exe dbcheck
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\erdic.exe serve
```

The example file sets a development API key. For a local Streamlit process, set `ERDIC_UI_API_KEY` to the same value and run `python -m streamlit run frontend/app.py`. Set `ERDIC_UI_BACKEND_URL` if the API runs at a different address.

## Tests and live checks

```bash
make test
make test-unit
make test-nodb
make cov
python scripts/verify_ingestion.py
python scripts/verify_hybrid.py
```

With no explicit test URL, PostgreSQL tests skip when the fallback server is unavailable. An explicitly unreachable test URL fails. Test database names must end in `_test`. Tests create a fresh schema and delete only that schema after the run. Unit tests use deterministic fixtures and require no database or model downloads.

The two HTTP scripts accept `--url` and `--api-key`. Run them against a live API from the checkout or the API container. They delete their temporary uploaded document after running. Search and answer audit rows persist by design.

## Configuration and deployment

See [.env.example](../.env.example) for core `ERDIC_*` settings. The API rejects non-local configurations without API keys, with debug enabled, or with wildcard CORS. The [.env](../.gitignore) file is ignored by Git and excluded from Docker build contexts. Compose maps its database and service URLs for container networking and keeps only local host port bindings. For real local model extras, set `ERDIC_API_EXTRAS=embeddings,llm`, or run `docker compose build --build-arg EXTRAS=embeddings,llm api` before starting the service.

Request logs are JSON with correlation IDs and configured secret redaction. Prometheus includes route latency and counts, provider calls and tokens, and workflow retries or outcomes. The benchmark runner also publishes metric gauges in its own process. MLflow is the persistent store for separately executed evaluation runs.
