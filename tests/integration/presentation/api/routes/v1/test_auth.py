import asyncio
import hashlib
import uuid
from uuid import uuid4

import pytest
from httpx2 import AsyncClient
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.infrastructure.database.models import UserModel
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


@pytest.mark.integration
async def test_register_user_returns_created(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    email = f"user-{uuid4()}@example.com"
    password = "secure-password-123"

    response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )

    assert response.status_code == 201

    data = response.json()

    assert data["email"] == email
    assert "id" in data
    assert "hashed_password" not in data
    assert set(data) == {"id", "email"}

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        user = await uow.users.get_by_email(email)

    assert user is not None
    assert user.email == email
    assert user.hashed_password != password


@pytest.mark.integration
async def test_register_user_with_existing_email_returns_conflict(
    client: AsyncClient,
) -> None:
    email = f"user-{uuid4()}@example.com"
    payload = {
        "email": email,
        "password": "secure-password-123",
    }

    first_response = await client.post(
        "/api/v1/auth/register",
        json=payload,
    )

    assert first_response.status_code == 201

    second_response = await client.post(
        "/api/v1/auth/register",
        json=payload,
    )

    assert second_response.status_code == 409
    assert second_response.json()["detail"] == "Email is already registered"


@pytest.mark.integration
async def test_register_user_with_short_password_returns_unprocessable_entity(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": f"user-{uuid4()}@example.com",
            "password": "short",
        },
    )

    assert response.status_code == 422
    assert "Password must contain at least 12 characters" in response.json()["detail"]


@pytest.mark.integration
async def test_login_user_returns_tokens(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    email = f"user-{uuid4()}@example.com"
    password = "secure-password-123"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["access_token"]
    assert data["refresh_token"]
    assert data["token_type"] == "bearer"

    refresh_token = data["refresh_token"]
    expected_hash = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        stored_token = await uow.refresh_tokens.get_by_hash(expected_hash)

    assert stored_token is not None
    assert stored_token.token_hash == expected_hash
    assert stored_token.token_hash != refresh_token


@pytest.mark.integration
async def test_login_with_unknown_email_returns_unauthorized(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": f"unknown-{uuid4()}@example.com",
            "password": "secure-password-123",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid credentials"
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.integration
async def test_login_with_wrong_password_returns_unauthorized(
    client: AsyncClient,
) -> None:
    email = f"user-{uuid4()}@example.com"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "secure-password-123",
        },
    )
    assert register_response.status_code == 201

    response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "wrong-password-123",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid credentials"


@pytest.mark.integration
async def test_login_with_inactive_user_returns_unauthorized(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    email = f"user-{uuid4()}@example.com"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "secure-password-123",
        },
    )
    assert register_response.status_code == 201

    async with session_factory() as session:
        await session.execute(
            update(UserModel).where(UserModel.email == email).values(is_active=False)
        )
        await session.commit()

    response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "secure-password-123",
        },
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid credentials"


async def test_refresh_token_rotates_tokens(client, session_factory):
    email = f"{uuid.uuid4()}@example.com"
    password = "StrongPassword123"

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
    old_refresh_token = login_response.json()["refresh_token"]

    response = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": old_refresh_token},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["access_token"]
    assert data["refresh_token"] != old_refresh_token
    assert data["token_type"] == "bearer"

    old_hash = hashlib.sha256(old_refresh_token.encode()).hexdigest()
    new_hash = hashlib.sha256(data["refresh_token"].encode()).hexdigest()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        old_token = await uow.refresh_tokens.get_by_hash(old_hash)
        new_token = await uow.refresh_tokens.get_by_hash(new_hash)

    assert old_token is not None
    assert old_token.revoked_at is not None
    assert new_token is not None
    assert new_token.revoked_at is None


async def test_refresh_with_invalid_token_returns_unauthorized(client):
    response = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": "invalid-refresh-token"},
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid refresh token"


async def test_refresh_with_revoked_token_returns_unauthorized(client):
    email = f"{uuid.uuid4()}@example.com"
    password = "StrongPassword123"

    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    old_token = login_response.json()["refresh_token"]

    first_refresh = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": old_token},
    )
    assert first_refresh.status_code == 200

    second_refresh = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": old_token},
    )

    assert second_refresh.status_code == 401


async def test_logout_revokes_refresh_token(client, session_factory):
    email = f"{uuid.uuid4()}@example.com"
    password = "StrongPassword123"

    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    refresh_token = login_response.json()["refresh_token"]
    token_hash = hashlib.sha256(refresh_token.encode()).hexdigest()

    response = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": refresh_token},
    )

    assert response.status_code == 204

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        stored_token = await uow.refresh_tokens.get_by_hash(token_hash)

    assert stored_token is not None
    assert stored_token.revoked_at is not None


async def test_logout_with_unknown_token_returns_no_content(client):
    response = await client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": "unknown-refresh-token"},
    )

    assert response.status_code == 204


async def test_get_current_user_returns_authenticated_user(client):
    email = f"{uuid.uuid4()}@example.com"
    password = "StrongPassword123"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    access_token = login_response.json()["access_token"]

    response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 200
    assert response.json()["email"] == email
    assert set(response.json()) == {"id", "email"}


async def test_get_current_user_without_token_returns_unauthorized(client):
    response = await client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


async def test_get_current_user_with_invalid_token_returns_unauthorized(client):
    response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401


async def test_get_current_user_with_inactive_user_returns_unauthorized(
    client,
    session_factory,
):
    email = f"{uuid.uuid4()}@example.com"
    password = "StrongPassword123"

    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    access_token = login_response.json()["access_token"]

    async with session_factory() as session:
        await session.execute(
            update(UserModel).where(UserModel.email == email).values(is_active=False)
        )
        await session.commit()

    response = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )

    assert response.status_code == 401


@pytest.mark.integration
async def test_concurrent_register_with_same_email_returns_one_created_and_one_conflict(
    client: AsyncClient,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    email = f"user-{uuid4()}@example.com"
    payload = {
        "email": email,
        "password": "secure-password-123",
    }

    responses = await asyncio.gather(
        client.post("/api/v1/auth/register", json=payload),
        client.post("/api/v1/auth/register", json=payload),
    )

    assert sorted(response.status_code for response in responses) == [201, 409]

    conflict_response = next(
        response for response in responses if response.status_code == 409
    )
    assert conflict_response.json()["detail"] == "Email is already registered"

    async with session_factory() as session:
        user_count = await session.scalar(
            select(func.count()).select_from(UserModel).where(UserModel.email == email)
        )

    assert user_count == 1
