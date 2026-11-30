from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.deactivate_organization import (
    DeactivateOrganization,
    DeactivateOrganizationCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@pytest.fixture
def uow():
    uow = AsyncMock()
    uow.organizations.get_by_id_for_update = AsyncMock()
    uow.organizations.update = AsyncMock()
    uow.memberships.get_by_user_and_organization = AsyncMock()
    uow.commit = AsyncMock()
    uow.__aenter__.return_value = uow
    uow.__aexit__.return_value = None
    return uow


@pytest.fixture
def organization():
    return Organization(name="Test organization")


@pytest.fixture
def owner_membership(organization):
    return Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )


async def execute(uow, organization, membership):
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.organizations.update.return_value = organization

    return await DeactivateOrganization(uow).execute(
        DeactivateOrganizationCommand(
            organization_id=organization.id,
            requester_id=membership.user_id,
        )
    )


@pytest.mark.asyncio
async def test_owner_can_deactivate_organization(uow, organization, owner_membership):
    result = await execute(uow, organization, owner_membership)

    assert result.is_active is False
    uow.organizations.update.assert_awaited_once_with(organization)
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_organization_not_found(uow):
    uow.organizations.get_by_id_for_update.return_value = None

    with pytest.raises(EntityNotFoundError):
        await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(uuid4(), uuid4())
        )

    uow.organizations.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_organization_already_inactive(uow, organization):
    organization.is_active = False
    uow.organizations.get_by_id_for_update.return_value = organization

    with pytest.raises(BusinessRuleViolationError):
        await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(organization.id, uuid4())
        )

    uow.organizations.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_requester_without_membership(uow, organization):
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = None

    with pytest.raises(PermissionDeniedError):
        await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(organization.id, uuid4())
        )

    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_requester_with_inactive_membership(uow, organization):
    membership = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.OWNER,
        is_active=False,
    )
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership

    with pytest.raises(PermissionDeniedError):
        await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(organization.id, membership.user_id)
        )

    uow.commit.assert_not_awaited()


@pytest.mark.parametrize(
    "role",
    [MembershipRole.ADMIN, MembershipRole.MEMBER],
)
@pytest.mark.asyncio
async def test_non_owner_cannot_deactivate_organization(uow, organization, role):
    membership = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=role,
    )

    with pytest.raises(PermissionDeniedError):
        await execute(uow, organization, membership)

    uow.organizations.update.assert_not_awaited()
    uow.commit.assert_not_awaited()
