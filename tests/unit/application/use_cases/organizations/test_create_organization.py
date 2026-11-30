from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.create_organization import (
    CreateOrganization,
    CreateOrganizationCommand,
)
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


@pytest.fixture
def uow() -> MagicMock:
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)

    unit_of_work.users.get_by_id = AsyncMock()
    unit_of_work.organizations.create = AsyncMock()
    unit_of_work.memberships.create = AsyncMock()
    unit_of_work.commit = AsyncMock()
    unit_of_work.rollback = AsyncMock()

    return unit_of_work


@pytest.mark.asyncio
async def test_create_organization_success(uow: MagicMock) -> None:
    user_id = uuid4()
    user = MagicMock(id=user_id, is_active=True)
    uow.users.get_by_id.return_value = user

    use_case = CreateOrganization(uow)
    command = CreateOrganizationCommand(
        user_id=user_id,
        organization_name="Acme",
    )

    result = await use_case.execute(command)

    assert isinstance(result, Organization)
    assert result.name == "Acme"

    uow.organizations.create.assert_awaited_once()
    uow.memberships.create.assert_awaited_once()
    uow.commit.assert_awaited_once()

    membership = uow.memberships.create.await_args.args[0]
    assert membership.user_id == user_id
    assert membership.organization_id == result.id
    assert membership.role == MembershipRole.OWNER


@pytest.mark.asyncio
async def test_create_organization_user_not_found(
    uow: MagicMock,
) -> None:
    user_id = uuid4()
    uow.users.get_by_id.return_value = None

    use_case = CreateOrganization(uow)
    command = CreateOrganizationCommand(
        user_id=user_id,
        organization_name="Acme",
    )

    with pytest.raises(EntityNotFoundError, match="User not found"):
        await use_case.execute(command)

    uow.organizations.create.assert_not_awaited()
    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_organization_inactive_user(
    uow: MagicMock,
) -> None:
    user_id = uuid4()
    user = MagicMock(id=user_id, is_active=False)
    uow.users.get_by_id.return_value = user

    use_case = CreateOrganization(uow)
    command = CreateOrganizationCommand(
        user_id=user_id,
        organization_name="Acme",
    )

    with pytest.raises(ValueError, match="Inactive users"):
        await use_case.execute(command)

    uow.organizations.create.assert_not_awaited()
    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_organization_rolls_back_on_membership_error(
    uow: MagicMock,
) -> None:
    user_id = uuid4()
    user = MagicMock(id=user_id, is_active=True)
    uow.users.get_by_id.return_value = user
    uow.memberships.create.side_effect = RuntimeError("Database error")

    use_case = CreateOrganization(uow)
    command = CreateOrganizationCommand(
        user_id=user_id,
        organization_name="Acme",
    )

    with pytest.raises(RuntimeError, match="Database error"):
        await use_case.execute(command)

    uow.organizations.create.assert_awaited_once()
    uow.memberships.create.assert_awaited_once()
    uow.commit.assert_not_awaited()
    uow.__aexit__.assert_awaited_once()
