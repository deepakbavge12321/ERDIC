PYTHON ?= python3.11
VENV ?= .venv
BIN := $(VENV)/bin
PY := $(BIN)/python

.PHONY: dev db-start db-setup migrate migration dbcheck check serve test test-unit test-nodb cov lint typecheck docker-up docker-logs docker-down

dev:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -e '.[dev,frontend]'
	test -f .env || cp .env.example .env

db-start:
	brew services start postgresql@17

db-setup:
	$(BIN)/erdic db-setup

migrate:
	$(BIN)/erdic initdb

migration:
	test -n "$(m)"
	$(BIN)/alembic revision --autogenerate -m "$(m)"

dbcheck:
	$(BIN)/erdic dbcheck

serve:
	$(BIN)/erdic serve

lint:
	$(PY) -m ruff check src frontend migrations scripts tests evaluation

typecheck:
	$(PY) -m mypy src

check: lint typecheck test

test:
	$(PY) -m pytest

test-unit:
	$(PY) -m pytest tests/unit

test-nodb:
	$(PY) -m pytest -m 'not db'

cov:
	$(PY) -m pytest --cov=erdic --cov-report=term-missing

docker-up:
	docker compose up --build -d

docker-logs:
	docker compose logs --follow

docker-down:
	docker compose down
