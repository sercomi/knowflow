from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.auth.register_user import RegisterUser
from knowflow.domain.entities.user import User
from knowflow.domain.exceptions import EmailAlreadyRegisteredError


@pytest.fixture
def uow():
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.users.get_by_email = AsyncMock(return_value=None)
    unit_of_work.users.create = AsyncMock()
    unit_of_work.commit = AsyncMock()
    return unit_of_work


@pytest.fixture
def password_hasher():
    hasher = MagicMock()
    hasher.hash.return_value = "hashed-password"
    return hasher


@pytest.fixture
def use_case(uow, password_hasher):
    return RegisterUser(
        unit_of_work=uow,
        password_hasher=password_hasher,
    )


@pytest.mark.asyncio
async def test_register_user_success(
    use_case,
    uow,
    password_hasher,
):
    result = await use_case.execute(
        email="  USER@example.com ",
        password="secure-password-123",
    )

    assert result.email == "user@example.com"
    assert result.user_id is not None

    password_hasher.hash.assert_called_once_with("secure-password-123")
    uow.users.get_by_email.assert_awaited_once_with("user@example.com")

    created_user = uow.users.create.await_args.args[0]

    assert isinstance(created_user, User)
    assert created_user.email == "user@example.com"
    assert created_user.hashed_password == "hashed-password"

    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_register_user_rejects_empty_email(use_case, uow):
    with pytest.raises(ValueError, match="Email is required"):
        await use_case.execute(
            email="   ",
            password="secure-password-123",
        )

    uow.users.get_by_email.assert_not_awaited()
    uow.users.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_register_user_rejects_short_password(use_case, uow):
    with pytest.raises(ValueError, match="Password must contain"):
        await use_case.execute(
            email="user@example.com",
            password="short",
        )

    uow.users.get_by_email.assert_not_awaited()
    uow.users.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_register_user_rejects_duplicate_email(use_case, uow):
    existing_user = User(
        id=uuid4(),
        email="user@example.com",
        hashed_password="existing-hash",
    )
    uow.users.get_by_email.return_value = existing_user

    with pytest.raises(
        EmailAlreadyRegisteredError, match="Email is already registered"
    ):
        await use_case.execute(
            email="existing@example.com",
            password="secure-password-123",
        )

    uow.users.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_register_user_rolls_back_on_repository_error(
    use_case,
    uow,
):
    uow.users.create.side_effect = RuntimeError("Database error")

    with pytest.raises(RuntimeError, match="Database error"):
        await use_case.execute(
            email="user@example.com",
            password="secure-password-123",
        )

    uow.commit.assert_not_awaited()
    uow.__aexit__.assert_awaited_once()
