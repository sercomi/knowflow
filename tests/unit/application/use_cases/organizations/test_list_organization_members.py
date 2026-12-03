from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.list_organization_members import (
    ListOrganizationMembers,
    ListOrganizationMembersQuery,
)
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError, PermissionDeniedError


@pytest.fixture
def uow() -> MagicMock:
    unit_of_work = MagicMock()
    unit_of_work.__aenter__ = AsyncMock(return_value=unit_of_work)
    unit_of_work.__aexit__ = AsyncMock(return_value=None)

    unit_of_work.organizations.get_by_id = AsyncMock()
    unit_of_work.memberships.get_by_user_and_organization = AsyncMock()
    unit_of_work.memberships.list_by_organization = AsyncMock()

    return unit_of_work


@pytest.fixture
def query() -> ListOrganizationMembersQuery:
    return ListOrganizationMembersQuery(
        organization_id=uuid4(),
        requester_id=uuid4(),
    )


@pytest.fixture
def active_organization() -> MagicMock:
    return MagicMock(is_active=True)


@pytest.fixture
def active_membership(query: ListOrganizationMembersQuery) -> MagicMock:
    return MagicMock(
        user_id=query.requester_id,
        organization_id=query.organization_id,
        role=MembershipRole.MEMBER,
        is_active=True,
    )


@pytest.mark.asyncio
async def test_list_organization_members_success(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
    active_organization: MagicMock,
    active_membership: MagicMock,
) -> None:
    member = MagicMock(
        is_active=True,
        role=MembershipRole.MEMBER,
    )
    admin = MagicMock(
        is_active=True,
        role=MembershipRole.ADMIN,
    )
    inactive_member = MagicMock(
        is_active=False,
        role=MembershipRole.MEMBER,
    )

    uow.organizations.get_by_id.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = active_membership
    uow.memberships.list_by_organization.return_value = [
        active_membership,
        member,
        admin,
        inactive_member,
    ]

    use_case = ListOrganizationMembers(uow)

    result = await use_case.execute(query)

    assert result == [active_membership, member, admin]
    assert len(result) == 3

    uow.organizations.get_by_id.assert_awaited_once_with(query.organization_id)
    uow.memberships.get_by_user_and_organization.assert_awaited_once_with(
        query.requester_id,
        query.organization_id,
    )
    uow.memberships.list_by_organization.assert_awaited_once_with(query.organization_id)


@pytest.mark.asyncio
async def test_list_organization_members_organization_not_found(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
) -> None:
    uow.organizations.get_by_id.return_value = None

    use_case = ListOrganizationMembers(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(query)

    uow.memberships.get_by_user_and_organization.assert_not_awaited()
    uow.memberships.list_by_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_organization_members_inactive_organization(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
) -> None:
    uow.organizations.get_by_id.return_value = MagicMock(is_active=False)

    use_case = ListOrganizationMembers(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(query)

    uow.memberships.get_by_user_and_organization.assert_not_awaited()
    uow.memberships.list_by_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_organization_members_requester_without_membership(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = ListOrganizationMembers(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(query)

    uow.memberships.list_by_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_organization_members_inactive_requester_membership(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
    active_organization: MagicMock,
) -> None:
    uow.organizations.get_by_id.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = MagicMock(
        is_active=False,
        role=MembershipRole.MEMBER,
    )

    use_case = ListOrganizationMembers(uow)

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(query)

    uow.memberships.list_by_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_organization_members_admin_success(
    uow: MagicMock,
    query: ListOrganizationMembersQuery,
    active_organization: MagicMock,
) -> None:
    admin_membership = MagicMock(
        is_active=True,
        role=MembershipRole.ADMIN,
    )
    members = [
        MagicMock(is_active=True, role=MembershipRole.MEMBER),
    ]

    uow.organizations.get_by_id.return_value = active_organization
    uow.memberships.get_by_user_and_organization.return_value = admin_membership
    uow.memberships.list_by_organization.return_value = members

    use_case = ListOrganizationMembers(uow)

    result = await use_case.execute(query)

    assert result == members
    uow.memberships.list_by_organization.assert_awaited_once_with(query.organization_id)
