from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.add_member import (
    AddMember,
    AddMemberCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    DuplicateEntityError,
    EntityNotFoundError,
    PermissionDeniedError,
)


@pytest.fixture
def uow() -> MagicMock:
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)

    unit_of_work.organizations.get_by_id_for_update = AsyncMock()
    unit_of_work.users.get_by_id = AsyncMock()
    unit_of_work.memberships.get_by_user_and_organization = AsyncMock()
    unit_of_work.memberships.create = AsyncMock()
    unit_of_work.commit = AsyncMock()

    return unit_of_work


@pytest.fixture
def command() -> AddMemberCommand:
    return AddMemberCommand(
        organization_id=uuid4(),
        requester_id=uuid4(),
        user_id=uuid4(),
        role=MembershipRole.MEMBER,
    )


@pytest.fixture
def active_organization() -> MagicMock:
    return MagicMock(is_active=True)


@pytest.fixture
def active_user(command: AddMemberCommand) -> MagicMock:
    return MagicMock(id=command.user_id, is_active=True)


@pytest.fixture
def owner_membership(command: AddMemberCommand) -> MagicMock:
    return MagicMock(
        user_id=command.requester_id,
        organization_id=command.organization_id,
        role=MembershipRole.OWNER,
        is_active=True,
    )


@pytest.mark.asyncio
async def test_add_member_success(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    active_user: MagicMock,
    owner_membership: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.users.get_by_id.return_value = active_user
    uow.memberships.get_by_user_and_organization.side_effect = [
        owner_membership,
        None,
    ]

    use_case = AddMember(uow)

    result = await use_case.execute(command)

    assert isinstance(result, Membership)
    assert result.user_id == command.user_id
    assert result.organization_id == command.organization_id
    assert result.role == MembershipRole.MEMBER

    uow.memberships.create.assert_awaited_once()
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_add_member_admin_success(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    active_user: MagicMock,
) -> None:
    admin_membership = MagicMock(
        role=MembershipRole.ADMIN,
        is_active=True,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.users.get_by_id.return_value = active_user
    uow.memberships.get_by_user_and_organization.side_effect = [
        admin_membership,
        None,
    ]

    use_case = AddMember(uow)

    result = await use_case.execute(command)

    assert result.role == MembershipRole.MEMBER
    uow.memberships.create.assert_awaited_once()
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
async def test_add_member_organization_not_found(
    uow: MagicMock,
    command: AddMemberCommand,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = None

    use_case = AddMember(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_inactive_organization(
    uow: MagicMock,
    command: AddMemberCommand,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = MagicMock(is_active=False)

    use_case = AddMember(uow)

    with pytest.raises(BusinessRuleViolationError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_requester_without_membership(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = AddMember(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(command)

    uow.users.get_by_id.assert_not_awaited()
    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_inactive_requester_membership(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = MagicMock(
        role=MembershipRole.OWNER,
        is_active=False,
    )

    use_case = AddMember(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_requester_without_permissions(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = MagicMock(
        role=MembershipRole.MEMBER,
        is_active=True,
    )

    use_case = AddMember(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(command)

    uow.users.get_by_id.assert_not_awaited()
    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_user_not_found(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    owner_membership: MagicMock,
) -> None:
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.users.get_by_id.return_value = None

    use_case = AddMember(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_inactive_user(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    active_user: MagicMock,
    owner_membership: MagicMock,
) -> None:
    active_user.is_active = False
    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership
    uow.users.get_by_id.return_value = active_user

    use_case = AddMember(uow)

    with pytest.raises(BusinessRuleViolationError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_duplicate(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    active_user: MagicMock,
    owner_membership: MagicMock,
) -> None:
    existing_membership = MagicMock(is_active=True)

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.users.get_by_id.return_value = active_user
    uow.memberships.get_by_user_and_organization.side_effect = [
        owner_membership,
        existing_membership,
    ]

    use_case = AddMember(uow)

    with pytest.raises(DuplicateEntityError):
        await use_case.execute(command)

    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_member_cannot_assign_owner(
    uow: MagicMock,
    command: AddMemberCommand,
    active_organization: MagicMock,
    owner_membership: MagicMock,
) -> None:
    command = AddMemberCommand(
        organization_id=command.organization_id,
        requester_id=command.requester_id,
        user_id=command.user_id,
        role=MembershipRole.OWNER,
    )

    uow.organizations.get_by_id_for_update.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = owner_membership

    use_case = AddMember(uow)

    with pytest.raises(BusinessRuleViolationError):
        await use_case.execute(command)

    uow.users.get_by_id.assert_not_awaited()
    uow.memberships.create.assert_not_awaited()
    uow.commit.assert_not_awaited()
