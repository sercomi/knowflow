import hashlib
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.exceptions.invalid_credentials import (
    InvalidCredentialsError,
)
from knowflow.application.use_cases.auth.login_user import LoginUser
from knowflow.domain.entities.refresh_token import RefreshToken
from knowflow.domain.entities.user import User


@pytest.fixture
def uow():
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.users.get_by_email = AsyncMock(return_value=None)
    unit_of_work.refresh_tokens.create = AsyncMock()
    unit_of_work.commit = AsyncMock()
    return unit_of_work


@pytest.fixture
def password_hasher():
    hasher = MagicMock()
    hasher.verify.return_value = True
    return hasher


@pytest.fixture
def token_service():
    service = MagicMock()
    service.create_access_token.return_value = "access-token"
    service.create_refresh_token.return_value = "raw-refresh-token"
    return service


@pytest.fixture
def active_user():
    return User(
        id=uuid4(),
        email="user@example.com",
        hashed_password="argon2-hash",
        is_active=True,
    )


@pytest.fixture
def use_case(uow, password_hasher, token_service):
    return LoginUser(
        unit_of_work=uow,
        password_hasher=password_hasher,
        token_service=token_service,
    )


@pytest.mark.asyncio
async def test_login_user_success(
    use_case,
    uow,
    password_hasher,
    token_service,
    active_user,
):
    uow.users.get_by_email.return_value = active_user

    result = await use_case.execute(
        email=" USER@example.com ",
        password="correct-password",
    )

    assert result.access_token == "access-token"
    assert result.refresh_token == "raw-refresh-token"
    assert result.token_type == "bearer"

    uow.users.get_by_email.assert_awaited_once_with("user@example.com")
    password_hasher.verify.assert_called_once_with(
        "correct-password",
        active_user.hashed_password,
    )

    token_service.create_access_token.assert_called_once()
    token_service.create_refresh_token.assert_called_once()

    refresh_token = uow.refresh_tokens.create.await_args.args[0]

    assert isinstance(refresh_token, RefreshToken)
    assert refresh_token.user_id == active_user.id
    assert refresh_token.token_hash == hashlib.sha256(b"raw-refresh-token").hexdigest()
    assert refresh_token.expires_at > datetime.now(UTC)

    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_login_user_rejects_unknown_email(use_case, uow):
    with pytest.raises(InvalidCredentialsError, match="Invalid credentials"):
        await use_case.execute(
            email="unknown@example.com",
            password="password",
        )

    uow.refresh_tokens.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_login_user_rejects_inactive_user(
    use_case,
    uow,
    active_user,
):
    active_user.is_active = False
    uow.users.get_by_email.return_value = active_user

    with pytest.raises(InvalidCredentialsError, match="Invalid credentials"):
        await use_case.execute(
            email="user@example.com",
            password="password",
        )

    uow.refresh_tokens.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_login_user_rejects_invalid_password(
    use_case,
    uow,
    password_hasher,
    active_user,
):
    uow.users.get_by_email.return_value = active_user
    password_hasher.verify.return_value = False

    with pytest.raises(InvalidCredentialsError, match="Invalid credentials"):
        await use_case.execute(
            email="user@example.com",
            password="wrong-password",
        )

    uow.refresh_tokens.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_login_user_does_not_store_raw_refresh_token(
    use_case,
    uow,
    active_user,
):
    uow.users.get_by_email.return_value = active_user

    await use_case.execute(
        email="user@example.com",
        password="correct-password",
    )

    refresh_token = uow.refresh_tokens.create.await_args.args[0]

    assert refresh_token.token_hash != "raw-refresh-token"
    assert len(refresh_token.token_hash) == 64


@pytest.mark.asyncio
async def test_login_user_rolls_back_on_persistence_error(
    use_case,
    uow,
    active_user,
):
    uow.users.get_by_email.return_value = active_user
    uow.refresh_tokens.create.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await use_case.execute(
            email="user@example.com",
            password="correct-password",
        )

    uow.commit.assert_not_awaited()
    uow.__aexit__.assert_awaited_once()
