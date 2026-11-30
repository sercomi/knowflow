from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.change_member_role import (
    ChangeMemberRole,
    ChangeMemberRoleCommand,
)
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@pytest.fixture
def uow() -> MagicMock:
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)

    unit_of_work.organizations.get_by_id_for_update = AsyncMock()
    unit_of_work.memberships.get_by_user_and_organization = AsyncMock()
    unit_of_work.memberships.get_by_id = AsyncMock()
    unit_of_work.memberships.count_active_owners = AsyncMock()
    unit_of_work.memberships.update = AsyncMock()
    unit_of_work.commit = AsyncMock()

    return unit_of_work


@pytest.fixture
def command() -> ChangeMemberRoleCommand:
    return ChangeMemberRoleCommand(
        organization_id=uuid4(),
        requester_id=uuid4(),
        membership_id=uuid4(),
        new_role=MembershipRole.ADMIN,
    )


@pytest.fixture
def owner_membership(command: ChangeMemberRoleCommand) -> MagicMock:
    return MagicMock(
        id=uuid4(),
        user_id=command.requester_id,
        organization_id=command.organization_id,
        role=MembershipRole.OWNER,
        is_active=True,
    )


@pytest.fixture
def target_membership(command: ChangeMemberRoleCommand) -> MagicMock:
    return MagicMock(
        id=command.membership_id,
        user_id=uuid4(),
        organization_id=command.organization_id,
        role=MembershipRole.MEMBER,
        is_active=True,
    )


@pytest.fixture
def active_organization() -> MagicMock:
    return MagicMock(is_active=True)


@pytest.mark.asyncio
async def test_owner_can_change_member_role(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    target_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = target_membership
    uow.memberships.update.side_effect = lambda membership, organization_id: membership

    use_case = ChangeMemberRole(uow)

    result = await use_case.execute(command)

    assert result.role == MembershipRole.ADMIN
    uow.memberships.get_by_id.assert_awaited_once_with(
        command.membership_id,
        command.organization_id,
    )
    uow.memberships.update.assert_awaited_once_with(
        target_membership,
        command.organization_id,
    )
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_admin_can_change_member_role(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    target_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    admin_membership = MagicMock(
        role=MembershipRole.ADMIN,
        is_active=True,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = admin_membership
    uow.memberships.get_by_id.return_value = target_membership
    uow.memberships.update.side_effect = lambda membership, organization_id: membership

    use_case = ChangeMemberRole(uow)

    result = await use_case.execute(command)

    assert result.role == MembershipRole.ADMIN
    uow.memberships.update.assert_awaited_once_with(
        target_membership,
        command.organization_id,
    )
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_organization_not_found(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = None

    with pytest.raises(EntityNotFoundError):
        await ChangeMemberRole(uow).execute(command)

    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_organization(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = MagicMock(is_active=False)

    with pytest.raises(BusinessRuleViolationError):
        await ChangeMemberRole(uow).execute(command)

    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_requester_without_membership(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = None

    with pytest.raises(PermissionDeniedError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_member_cannot_change_roles(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    active_organization: MagicMock,
) -> None:
    member = MagicMock(
        role=MembershipRole.MEMBER,
        is_active=True,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = member

    with pytest.raises(PermissionDeniedError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.get_by_id.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_admin_cannot_modify_owner(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    active_organization: MagicMock,
) -> None:
    admin = MagicMock(role=MembershipRole.ADMIN, is_active=True)
    target_owner = MagicMock(
        organization_id=command.organization_id,
        role=MembershipRole.OWNER,
        is_active=True,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = admin
    uow.memberships.get_by_id.return_value = target_owner

    with pytest.raises(PermissionDeniedError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_admin_cannot_assign_owner(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    active_organization: MagicMock,
    target_membership: MagicMock,
) -> None:
    command = ChangeMemberRoleCommand(
        organization_id=command.organization_id,
        requester_id=command.requester_id,
        membership_id=command.membership_id,
        new_role=MembershipRole.OWNER,
    )

    admin = MagicMock(role=MembershipRole.ADMIN, is_active=True)

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = admin
    uow.memberships.get_by_id.return_value = target_membership

    with pytest.raises(PermissionDeniedError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_cannot_demote_last_owner(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    command = ChangeMemberRoleCommand(
        organization_id=command.organization_id,
        requester_id=command.requester_id,
        membership_id=uuid4(),
        new_role=MembershipRole.MEMBER,
    )

    target_owner = MagicMock(
        id=command.membership_id,
        organization_id=command.organization_id,
        role=MembershipRole.OWNER,
        is_active=True,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = target_owner
    uow.memberships.count_active_owners.return_value = 1

    with pytest.raises(BusinessRuleViolationError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_can_demote_owner_when_another_owner_exists(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    target_owner = MagicMock(
        id=command.membership_id,
        organization_id=command.organization_id,
        role=MembershipRole.OWNER,
        is_active=True,
    )

    command = ChangeMemberRoleCommand(
        organization_id=command.organization_id,
        requester_id=command.requester_id,
        membership_id=command.membership_id,
        new_role=MembershipRole.MEMBER,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = target_owner
    uow.memberships.count_active_owners.return_value = 2
    uow.memberships.update.side_effect = lambda membership, organization_id: membership

    result = await ChangeMemberRole(uow).execute(command)

    assert result.role == MembershipRole.MEMBER
    uow.memberships.update.assert_awaited_once_with(
        target_owner,
        command.organization_id,
    )
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_target_membership_not_found(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_target_membership_from_another_organization(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership

    # El repositorio filtra por membership_id y organization_id.
    # Una membresía de otra organización debe devolver None.
    uow.memberships.get_by_id.return_value = None

    with pytest.raises(EntityNotFoundError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.get_by_id.assert_awaited_once_with(
        command.membership_id,
        command.organization_id,
    )
    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_cannot_change_inactive_membership(
    uow: MagicMock,
    command: ChangeMemberRoleCommand,
    owner_membership: MagicMock,
    active_organization: MagicMock,
) -> None:
    target = MagicMock(
        organization_id=command.organization_id,
        role=MembershipRole.MEMBER,
        is_active=False,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.memberships.get_by_id.return_value = target

    with pytest.raises(BusinessRuleViolationError):
        await ChangeMemberRole(uow).execute(command)

    uow.memberships.update.assert_not_awaited()
    uow.commit.assert_not_awaited()
