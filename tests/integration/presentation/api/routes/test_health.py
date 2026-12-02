from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from knowflow.main import app


def test_health_returns_ok() -> None:
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "knowflow",
    }


@pytest.mark.asyncio
async def test_readiness_returns_200_when_database_is_available(client):
    response = await client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


@pytest.mark.asyncio
async def test_readiness_returns_503_when_database_is_unavailable(
    client,
    app,
):
    session_factory = MagicMock()
    session_factory.return_value.__aenter__ = AsyncMock(
        side_effect=OperationalError(
            "SELECT 1",
            {},
            Exception("Connection refused"),
        )
    )
    session_factory.return_value.__aexit__ = AsyncMock(return_value=None)

    app.state.session_factory = session_factory

    response = await client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}


@pytest.mark.asyncio
async def test_liveness_returns_200_when_database_is_unavailable(
    client,
    app,
):
    session_factory = MagicMock()
    session_factory.return_value.__aenter__ = AsyncMock(
        side_effect=OperationalError(
            "SELECT 1",
            {},
            Exception("Connection refused"),
        )
    )
    session_factory.return_value.__aexit__ = AsyncMock(return_value=None)

    app.state.session_factory = session_factory

    response = await client.get("/health")

    assert response.status_code == 200
