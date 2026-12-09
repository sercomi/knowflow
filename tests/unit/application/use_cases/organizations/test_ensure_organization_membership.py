from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations import (
    ensure_organization_membership,
)
from knowflow.domain.exceptions import EntityNotFoundError


@pytest.fixture
def uow() -> MagicMock:
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)
    unit_of_work.organizations.get_by_id = AsyncMock()
    unit_of_work.memberships.get_by_user_and_organization = AsyncMock()
    return unit_of_work


@pytest.fixture
def organization_id() -> object:
    return uuid4()


@pytest.fixture
def requester_id() -> object:
    return uuid4()


@pytest.mark.asyncio
async def test_ensure_organization_membership_success(
    uow: MagicMock,
    organization_id,
    requester_id,
) -> None:
    uow.organizations.get_by_id.return_value = MagicMock(is_active=True)
    uow.memberships.get_by_user_and_organization.return_value = MagicMock(
        is_active=True,
    )

    use_case = ensure_organization_membership.EnsureOrganizationMembership(uow)

    result = await use_case.execute(
        organization_id=organization_id,
        requester_id=requester_id,
    )

    assert result is None
    uow.organizations.get_by_id.assert_awaited_once_with(organization_id)
    uow.memberships.get_by_user_and_organization.assert_awaited_once_with(
        requester_id,
        organization_id,
    )


@pytest.mark.asyncio
async def test_ensure_organization_membership_organization_not_found(
    uow: MagicMock,
    organization_id,
    requester_id,
) -> None:
    uow.organizations.get_by_id.return_value = None

    use_case = ensure_organization_membership.EnsureOrganizationMembership(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )

    uow.memberships.get_by_user_and_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_organization_membership_inactive_organization(
    uow: MagicMock,
    organization_id,
    requester_id,
) -> None:
    uow.organizations.get_by_id.return_value = MagicMock(is_active=False)

    use_case = ensure_organization_membership.EnsureOrganizationMembership(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )

    uow.memberships.get_by_user_and_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_ensure_organization_membership_without_membership(
    uow: MagicMock,
    organization_id,
    requester_id,
) -> None:
    uow.organizations.get_by_id.return_value = MagicMock(is_active=True)
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = ensure_organization_membership.EnsureOrganizationMembership(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )


@pytest.mark.asyncio
async def test_ensure_organization_membership_inactive_membership(
    uow: MagicMock,
    organization_id,
    requester_id,
) -> None:
    uow.organizations.get_by_id.return_value = MagicMock(is_active=True)
    uow.memberships.get_by_user_and_organization.return_value = MagicMock(
        is_active=False,
    )

    use_case = ensure_organization_membership.EnsureOrganizationMembership(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization_id,
            requester_id=requester_id,
        )
