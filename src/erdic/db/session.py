from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session

from erdic.core.config import get_settings, postgres_url
from erdic.core.errors import ErdicError


@lru_cache(maxsize=8)
def engine_for(url: str) -> Engine:
    return create_engine(postgres_url(url), pool_pre_ping=True, connect_args={"connect_timeout": 5})


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    engine = engine if engine is not None else engine_for(get_settings().database_url.get_secret_value())
    with Session(engine) as session, session.begin():
        yield session


def check_database(engine: Engine) -> dict[str, str]:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
        version = conn.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
    if not version:
        raise ErdicError("not_ready", "PostgreSQL is reachable but pgvector is missing", 503)
    return {"database": "ok", "pgvector": version}
