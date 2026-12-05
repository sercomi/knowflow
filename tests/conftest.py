from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from knowflow.config import settings
from knowflow.infrastructure.database.models.user import UserModel
from knowflow.infrastructure.storage.local_document_storage import (
    LocalDocumentStorage,
)
from knowflow.main import app as application
from tests.integration.helpers import create_organization


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
    )

    try:
        yield engine
    finally:
        await engine.dispose()


@pytest.fixture
def session_factory(
    db_engine: AsyncEngine,
) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=db_engine,
        expire_on_commit=False,
        autoflush=False,
    )


@pytest.fixture
async def session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with session_factory() as session:
        try:
            yield session
        finally:
            await session.rollback()


@pytest.fixture
def app(
    session_factory: async_sessionmaker[AsyncSession],
    tmp_path: Path,
) -> Iterator[FastAPI]:
    application.state.session_factory = session_factory
    application.state.document_storage = LocalDocumentStorage(
        base_path=tmp_path / "documents",
    )
    application.state.max_document_size_bytes = settings.max_document_size_bytes
    application.state.openai_client = None

    yield application

    application.dependency_overrides.clear()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)

    async with httpx2.AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as http_client:
        yield http_client


@dataclass(frozen=True, slots=True)
class AuthenticatedOrganization:
    user_id: UUID
    organization_id: UUID
    access_token: str


@pytest.fixture
async def authenticated_organization(
    client: httpx2.AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> AuthenticatedOrganization:
    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    access_token = login_response.json()["access_token"]

    async with session_factory() as session:
        user = await session.scalar(select(UserModel).where(UserModel.email == email))

    assert user is not None

    organization_id = await create_organization(
        session_factory=session_factory,
        user_id=user.id,
    )

    return AuthenticatedOrganization(
        user_id=user.id,
        organization_id=organization_id,
        access_token=access_token,
    )
