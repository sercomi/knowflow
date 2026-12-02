from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.exceptions.user_not_found import UserNotFoundError
from knowflow.application.use_cases.auth.get_current_user import (
    CurrentUserDTO,
    GetCurrentUser,
)
from knowflow.domain.entities.user import User


@pytest.fixture
def uow():
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.users.get_by_id = AsyncMock(return_value=None)
    return unit_of_work


@pytest.fixture
def use_case(uow):
    return GetCurrentUser(unit_of_work=uow)


@pytest.fixture
def active_user():
    return User(
        id=uuid4(),
        email="user@example.com",
        hashed_password="argon2-hash",
        is_active=True,
    )


@pytest.mark.asyncio
async def test_get_current_user_success(use_case, uow, active_user):
    uow.users.get_by_id.return_value = active_user

    result = await use_case.execute(user_id=active_user.id)

    assert result == CurrentUserDTO(
        id=active_user.id,
        email="user@example.com",
    )
    uow.users.get_by_id.assert_awaited_once_with(active_user.id)


@pytest.mark.asyncio
async def test_get_current_user_not_found(use_case, uow):
    user_id = uuid4()

    with pytest.raises(UserNotFoundError, match="User not found"):
        await use_case.execute(user_id=user_id)


@pytest.mark.asyncio
async def test_get_current_user_inactive(use_case, uow, active_user):
    active_user.is_active = False
    uow.users.get_by_id.return_value = active_user

    with pytest.raises(UserNotFoundError, match="User not found"):
        await use_case.execute(user_id=active_user.id)


@pytest.mark.asyncio
async def test_get_current_user_does_not_expose_password_hash(
    use_case,
    uow,
    active_user,
):
    uow.users.get_by_id.return_value = active_user

    result = await use_case.execute(user_id=active_user.id)

    assert not hasattr(result, "hashed_password")
    assert not hasattr(result, "password")
