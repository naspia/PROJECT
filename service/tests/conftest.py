"""Каждый тест получает чистую базу SQLite, таблицы в которой созданы настоящими миграциями."""

import os
from collections.abc import Iterator
from pathlib import Path

os.environ["MISO_JWT_SECRET"] = "test-secret-test-secret-test-secret-0000"
os.environ["MISO_ADMIN_USERNAME"] = "admin"
os.environ["MISO_ADMIN_PASSWORD"] = "test-password"

import pytest
from alembic.config import Config
from fastapi.testclient import TestClient

from alembic import command
from app.core.config import get_settings
from app.db.session import get_engine, get_session_factory
from app.main import create_app

SERVICE_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("MISO_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    for cached in (get_settings, get_engine, get_session_factory):
        cached.cache_clear()
    command.upgrade(Config(str(SERVICE_DIR / "alembic.ini")), "head")
    with TestClient(create_app()) as test_client:
        yield test_client
    get_engine().dispose()


@pytest.fixture
def token(client: TestClient) -> dict[str, str]:
    response = client.post("/auth/token", data={"username": "admin", "password": "test-password"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
