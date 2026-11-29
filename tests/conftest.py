import os

import pytest

TEST_DATABASE = os.environ.get("ERDIC_TEST_DATABASE_URL")


@pytest.fixture(autouse=True)
def clear_settings(monkeypatch):
    from erdic.core.config import get_settings

    for key in list(os.environ):
        if key.startswith("ERDIC_"):
            monkeypatch.delenv(key)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
