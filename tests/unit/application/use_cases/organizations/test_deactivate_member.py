from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.deactivate_member import (
    DeactivateMember,
    DeactivateMemberCommand,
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
    uow.memberships.get_by_user_and_organization = AsyncMock()
    uow.memberships.get_by_id = AsyncMock()
    uow.memberships.count_active_owners = AsyncMock()
    uow.memberships.update = AsyncMock()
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


@pytest.fixture
def member_membership(organization):
    return Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )


async def execute(
    uow,
    organization,
    requester,
    target,
):
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = requester
    uow.memberships.get_by_id.return_value = target
    uow.memberships.update.return_value = target

    return await DeactivateMember(uow).execute(
        DeactivateMemberCommand(
            organization_id=organization.id,
            requester_id=requester.user_id,
            membership_id=target.id,
        )
    )


@pytest.mark.asyncio
async def test_owner_can_deactivate_member(
    uow, organization, owner_membership, member_membership
):
    result = await execute(uow, organization, owner_membership, member_membership)

    assert result.is_active is False
    uow.memberships.get_by_id.assert_awaited_once_with(
        member_membership.id,
        organization.id,
    )
    uow.memberships.update.assert_awaited_once_with(
        member_membership,
        organization.id,
    )
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_owner_can_deactivate_admin(uow, organization, owner_membership):
    target = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.ADMIN,
    )

    await execute(uow, organization, owner_membership, target)

    assert target.is_active is False


@pytest.mark.asyncio
async def test_owner_can_deactivate_another_owner(uow, organization, owner_membership):
    target = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )
    uow.memberships.count_active_owners.return_value = 2

    await execute(uow, organization, owner_membership, target)

    assert target.is_active is False


@pytest.mark.asyncio
async def test_owner_cannot_deactivate_last_owner(uow, organization, owner_membership):
    uow.memberships.count_active_owners.return_value = 1

    with pytest.raises(BusinessRuleViolationError):
        await execute(uow, organization, owner_membership, owner_membership)

    assert owner_membership.is_active is True
    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_admin_can_deactivate_member(uow, organization, member_membership):
    requester = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.ADMIN,
    )

    await execute(uow, organization, requester, member_membership)

    assert member_membership.is_active is False


@pytest.mark.asyncio
async def test_admin_cannot_deactivate_owner(uow, organization, member_membership):
    requester = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.ADMIN,
    )
    target = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )

    with pytest.raises(PermissionDeniedError):
        await execute(uow, organization, requester, target)

    assert target.is_active is True
    uow.memberships.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_member_cannot_deactivate_members(uow, organization, member_membership):
    target = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    with pytest.raises(PermissionDeniedError):
        await execute(uow, organization, member_membership, target)

    uow.memberships.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_user_can_deactivate_own_membership(uow, organization, member_membership):
    await execute(uow, organization, member_membership, member_membership)

    assert member_membership.is_active is False


@pytest.mark.asyncio
async def test_owner_cannot_deactivate_self_if_last_owner(
    uow, organization, owner_membership
):
    uow.memberships.count_active_owners.return_value = 1

    with pytest.raises(BusinessRuleViolationError):
        await execute(uow, organization, owner_membership, owner_membership)

    assert owner_membership.is_active is True


@pytest.mark.asyncio
async def test_organization_not_found(uow):
    uow.organizations.get_by_id_for_update.return_value = None

    with pytest.raises(EntityNotFoundError):
        await DeactivateMember(uow).execute(
            DeactivateMemberCommand(uuid4(), uuid4(), uuid4())
        )

    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_organization(uow, organization):
    organization.is_active = False
    uow.organizations.get_by_id_for_update.return_value = organization

    with pytest.raises(BusinessRuleViolationError):
        await DeactivateMember(uow).execute(
            DeactivateMemberCommand(organization.id, uuid4(), uuid4())
        )

    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_requester_without_active_membership(uow, organization):
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = None

    with pytest.raises(PermissionDeniedError):
        await DeactivateMember(uow).execute(
            DeactivateMemberCommand(organization.id, uuid4(), uuid4())
        )


@pytest.mark.asyncio
async def test_target_membership_not_found(uow, organization, owner_membership):
    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await DeactivateMember(uow).execute(
            DeactivateMemberCommand(
                organization.id,
                owner_membership.user_id,
                uuid4(),
            )
        )

    uow.memberships.get_by_id.assert_awaited_once()
    uow.memberships.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_target_membership_from_another_organization(
    uow, organization, owner_membership
):
    target_id = uuid4()

    uow.organizations.get_by_id_for_update.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership

    # El repositorio debe devolver None al filtrar por otra organización.
    uow.memberships.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await DeactivateMember(uow).execute(
            DeactivateMemberCommand(
                organization.id,
                owner_membership.user_id,
                target_id,
            )
        )

    uow.memberships.get_by_id.assert_awaited_once_with(
        target_id,
        organization.id,
    )
    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_already_inactive_membership(
    uow, organization, owner_membership, member_membership
):
    member_membership.is_active = False

    with pytest.raises(BusinessRuleViolationError):
        await execute(uow, organization, owner_membership, member_membership)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()
