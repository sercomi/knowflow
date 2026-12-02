import hashlib
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.auth.logout_user import LogoutUser
from knowflow.domain.entities.refresh_token import RefreshToken


@pytest.fixture
def uow():
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.refresh_tokens.get_by_hash = AsyncMock(return_value=None)
    unit_of_work.refresh_tokens.update = AsyncMock()
    unit_of_work.commit = AsyncMock()
    return unit_of_work


@pytest.fixture
def use_case(uow):
    return LogoutUser(unit_of_work=uow)


@pytest.fixture
def active_refresh_token():
    return RefreshToken(
        user_id=uuid4(),
        token_hash=hashlib.sha256(b"refresh-token").hexdigest(),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )


@pytest.mark.asyncio
async def test_logout_revokes_active_refresh_token(
    use_case,
    uow,
    active_refresh_token,
):
    uow.refresh_tokens.get_by_hash.return_value = active_refresh_token

    await use_case.execute(refresh_token="refresh-token")

    expected_hash = hashlib.sha256(b"refresh-token").hexdigest()
    uow.refresh_tokens.get_by_hash.assert_awaited_once_with(expected_hash)

    assert active_refresh_token.is_revoked
    uow.refresh_tokens.update.assert_awaited_once_with(active_refresh_token)
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_logout_unknown_token_does_nothing(use_case, uow):
    await use_case.execute(refresh_token="unknown-token")

    uow.refresh_tokens.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_logout_already_revoked_token_does_nothing(
    use_case,
    uow,
    active_refresh_token,
):
    active_refresh_token.revoke()
    uow.refresh_tokens.get_by_hash.return_value = active_refresh_token

    await use_case.execute(refresh_token="refresh-token")

    uow.refresh_tokens.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_logout_rolls_back_on_repository_error(
    use_case,
    uow,
    active_refresh_token,
):
    uow.refresh_tokens.get_by_hash.return_value = active_refresh_token
    uow.refresh_tokens.update.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await use_case.execute(refresh_token="refresh-token")

    uow.commit.assert_not_awaited()
    uow.__aexit__.assert_awaited_once()
