import hashlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.exceptions.invalid_refresh_token import (
    InvalidRefreshTokenError,
)
from knowflow.application.use_cases.auth.refresh_access_token import (
    RefreshAccessToken,
)
from knowflow.domain.entities.refresh_token import RefreshToken
from knowflow.domain.entities.user import User


@pytest.fixture
def uow():
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.refresh_tokens.get_by_hash = AsyncMock(return_value=None)
    unit_of_work.refresh_tokens.revoke_if_valid = AsyncMock(return_value=True)
    unit_of_work.refresh_tokens.create = AsyncMock()
    unit_of_work.users.get_by_id = AsyncMock(return_value=None)
    unit_of_work.commit = AsyncMock()
    return unit_of_work


@pytest.fixture
def token_service():
    service = MagicMock()
    service.create_access_token.return_value = "new-access-token"
    service.create_refresh_token.return_value = "new-refresh-token"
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
def stored_refresh_token(active_user):
    return RefreshToken(
        user_id=active_user.id,
        token_hash=hashlib.sha256(b"old-refresh-token").hexdigest(),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )


@pytest.fixture
def use_case(uow, token_service):
    return RefreshAccessToken(
        unit_of_work=uow,
        token_service=token_service,
    )


@pytest.mark.asyncio
async def test_refresh_access_token_success(
    use_case,
    uow,
    token_service,
    active_user,
    stored_refresh_token,
):
    uow.refresh_tokens.get_by_hash.return_value = stored_refresh_token
    uow.users.get_by_id.return_value = active_user

    result = await use_case.execute(refresh_token="old-refresh-token")

    assert result.access_token == "new-access-token"
    assert result.refresh_token == "new-refresh-token"
    assert result.token_type == "bearer"

    expected_hash = hashlib.sha256(b"old-refresh-token").hexdigest()
    uow.refresh_tokens.get_by_hash.assert_awaited_once_with(expected_hash)

    uow.refresh_tokens.revoke_if_valid.assert_awaited_once()
    assert uow.refresh_tokens.revoke_if_valid.await_args.kwargs["now"].tzinfo is UTC

    new_token = uow.refresh_tokens.create.await_args.args[0]
    assert new_token.user_id == active_user.id
    assert new_token.token_hash == hashlib.sha256(b"new-refresh-token").hexdigest()

    token_service.create_access_token.assert_called_once()
    token_service.create_refresh_token.assert_called_once()
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_refresh_rejects_unknown_token(use_case, uow):
    with pytest.raises(InvalidRefreshTokenError, match="Invalid refresh token"):
        await use_case.execute(refresh_token="unknown-token")

    uow.users.get_by_id.assert_not_awaited()
    uow.refresh_tokens.revoke_if_valid.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_rejects_revoked_token(
    use_case,
    uow,
    stored_refresh_token,
):
    stored_refresh_token.revoke()
    uow.refresh_tokens.get_by_hash.return_value = stored_refresh_token

    with pytest.raises(InvalidRefreshTokenError, match="Invalid refresh token"):
        await use_case.execute(refresh_token="old-refresh-token")

    uow.users.get_by_id.assert_not_awaited()
    uow.refresh_tokens.revoke_if_valid.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_rejects_expired_token(
    use_case,
    uow,
    stored_refresh_token,
):
    stored_refresh_token.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    uow.refresh_tokens.get_by_hash.return_value = stored_refresh_token

    with pytest.raises(InvalidRefreshTokenError, match="Invalid refresh token"):
        await use_case.execute(refresh_token="old-refresh-token")

    uow.users.get_by_id.assert_not_awaited()
    uow.refresh_tokens.revoke_if_valid.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_rejects_inactive_user(
    use_case,
    uow,
    active_user,
    stored_refresh_token,
):
    active_user.is_active = False
    uow.refresh_tokens.get_by_hash.return_value = stored_refresh_token
    uow.users.get_by_id.return_value = active_user

    with pytest.raises(InvalidRefreshTokenError, match="Invalid refresh token"):
        await use_case.execute(refresh_token="old-refresh-token")

    uow.refresh_tokens.revoke_if_valid.assert_not_awaited()
    uow.refresh_tokens.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_refresh_rolls_back_on_persistence_error(
    use_case,
    uow,
    active_user,
    stored_refresh_token,
):
    uow.refresh_tokens.get_by_hash.return_value = stored_refresh_token
    uow.users.get_by_id.return_value = active_user
    uow.refresh_tokens.create.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await use_case.execute(refresh_token="old-refresh-token")

    uow.commit.assert_not_awaited()
    uow.__aexit__.assert_awaited_once()
