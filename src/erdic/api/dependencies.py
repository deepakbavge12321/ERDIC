from collections.abc import Iterator
from secrets import compare_digest
from typing import Annotated

from fastapi import Depends, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from erdic.core.errors import ErdicError
from erdic.db.session import session_scope

key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(request: Request, key: Annotated[str | None, Security(key_header)]) -> None:
    configured = request.app.state.settings.keys
    if not key or not any(compare_digest(key.encode(), expected.encode()) for expected in configured):
        raise ErdicError("unauthorized", "a valid X-API-Key is required", 401)


def get_session(request: Request) -> Iterator[Session]:
    with session_scope(request.app.state.engine) as session:
        yield session


DB = Annotated[Session, Depends(get_session, scope="function")]
