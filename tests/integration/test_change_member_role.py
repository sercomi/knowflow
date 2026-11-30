from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.change_member_role import (
    ChangeMemberRole,
    ChangeMemberRoleCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    PermissionDeniedError,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_owner_and_organization(session_factory):
    owner = User(
        email=f"owner-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name=f"Organization-{uuid4()}")

    owner_membership = Membership(
        user_id=owner.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(owner)
        await uow.organizations.create(organization)
        await uow.memberships.create(owner_membership)
        await uow.commit()

    return owner, organization, owner_membership


@pytest.mark.integration
async def test_owner_can_change_member_role(
    session_factory,
) -> None:
    owner, organization, _ = await create_owner_and_organization(session_factory)

    member = User(
        email=f"member-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    membership = Membership(
        user_id=member.id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(member)
        await uow.memberships.create(membership)
        await uow.commit()

    use_case = ChangeMemberRole(SqlAlchemyUnitOfWork(session_factory))

    result = await use_case.execute(
        ChangeMemberRoleCommand(
            organization_id=organization.id,
            requester_id=owner.id,
            membership_id=membership.id,
            new_role=MembershipRole.ADMIN,
        )
    )

    assert result.role == MembershipRole.ADMIN

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_id(membership.id, organization.id)

        assert persisted is not None
        assert persisted.role == MembershipRole.ADMIN


@pytest.mark.integration
async def test_owner_cannot_demote_last_owner(
    session_factory,
) -> None:
    owner, organization, owner_membership = await create_owner_and_organization(
        session_factory
    )

    use_case = ChangeMemberRole(SqlAlchemyUnitOfWork(session_factory))

    with pytest.raises(BusinessRuleViolationError):
        await use_case.execute(
            ChangeMemberRoleCommand(
                organization_id=organization.id,
                requester_id=owner.id,
                membership_id=owner_membership.id,
                new_role=MembershipRole.MEMBER,
            )
        )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_id(
            owner_membership.id, organization.id
        )

        assert persisted is not None
        assert persisted.role == MembershipRole.OWNER


@pytest.mark.integration
async def test_owner_can_demote_an_owner_when_another_owner_exists(
    session_factory,
) -> None:
    owner, organization, owner_membership = await create_owner_and_organization(
        session_factory
    )

    another_owner = User(
        email=f"another-owner-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    another_membership = Membership(
        user_id=another_owner.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(another_owner)
        await uow.memberships.create(another_membership)
        await uow.commit()

    use_case = ChangeMemberRole(SqlAlchemyUnitOfWork(session_factory))

    result = await use_case.execute(
        ChangeMemberRoleCommand(
            organization_id=organization.id,
            requester_id=owner.id,
            membership_id=another_membership.id,
            new_role=MembershipRole.MEMBER,
        )
    )

    assert result.role == MembershipRole.MEMBER

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_id(
            another_membership.id,
            organization.id,
        )

        assert persisted is not None
        assert persisted.role == MembershipRole.MEMBER


@pytest.mark.integration
async def test_admin_cannot_change_owner_role(
    session_factory,
) -> None:
    owner, organization, owner_membership = await create_owner_and_organization(
        session_factory
    )

    admin = User(
        email=f"admin-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    admin_membership = Membership(
        user_id=admin.id,
        organization_id=organization.id,
        role=MembershipRole.ADMIN,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(admin)
        await uow.memberships.create(admin_membership)
        await uow.commit()

    use_case = ChangeMemberRole(SqlAlchemyUnitOfWork(session_factory))

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(
            ChangeMemberRoleCommand(
                organization_id=organization.id,
                requester_id=admin.id,
                membership_id=owner_membership.id,
                new_role=MembershipRole.MEMBER,
            )
        )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_id(
            owner_membership.id,
            organization.id,
        )

        assert persisted is not None
        assert persisted.role == MembershipRole.OWNER
