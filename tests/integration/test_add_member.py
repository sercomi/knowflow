from uuid import uuid4

import pytest

from knowflow.application.use_cases.organizations.add_member import (
    AddMember,
    AddMemberCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    DuplicateEntityError,
    PermissionDeniedError,
)
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_organization_with_owner(
    session_factory,
    requester_role: MembershipRole = MembershipRole.OWNER,
) -> tuple[User, Organization]:
    requester = User(
        email=f"requester-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name=f"Organization-{uuid4()}")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(requester)
        await uow.organizations.create(organization)
        await uow.memberships.create(
            Membership(
                user_id=requester.id,
                organization_id=organization.id,
                role=requester_role,
            )
        )
        await uow.commit()

    return requester, organization


@pytest.mark.integration
async def test_owner_can_add_member(
    session_factory,
) -> None:
    requester, organization = await create_organization_with_owner(session_factory)
    new_user = User(
        email=f"member-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(new_user)
        await uow.commit()

    use_case = AddMember(SqlAlchemyUnitOfWork(session_factory))
    command = AddMemberCommand(
        organization_id=organization.id,
        requester_id=requester.id,
        user_id=new_user.id,
        role=MembershipRole.MEMBER,
    )

    result = await use_case.execute(command)

    assert result.user_id == new_user.id
    assert result.organization_id == organization.id
    assert result.role == MembershipRole.MEMBER

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_user_and_organization(
            new_user.id,
            organization.id,
        )

        assert persisted is not None
        assert persisted.is_active
        assert persisted.role == MembershipRole.MEMBER


@pytest.mark.integration
async def test_admin_can_add_member(
    session_factory,
) -> None:
    requester, organization = await create_organization_with_owner(
        session_factory,
        requester_role=MembershipRole.ADMIN,
    )
    new_user = User(
        email=f"admin-member-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(new_user)
        await uow.commit()

    use_case = AddMember(SqlAlchemyUnitOfWork(session_factory))
    command = AddMemberCommand(
        organization_id=organization.id,
        requester_id=requester.id,
        user_id=new_user.id,
        role=MembershipRole.MEMBER,
    )

    result = await use_case.execute(command)

    assert result.role == MembershipRole.MEMBER

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_user_and_organization(
            new_user.id,
            organization.id,
        )

        assert persisted is not None
        assert persisted.role == MembershipRole.MEMBER


@pytest.mark.integration
async def test_cannot_add_duplicate_member(
    session_factory,
) -> None:
    requester, organization = await create_organization_with_owner(session_factory)
    new_user = User(
        email=f"duplicate-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(new_user)
        await uow.memberships.create(
            Membership(
                user_id=new_user.id,
                organization_id=organization.id,
                role=MembershipRole.MEMBER,
            )
        )
        await uow.commit()

    use_case = AddMember(SqlAlchemyUnitOfWork(session_factory))
    command = AddMemberCommand(
        organization_id=organization.id,
        requester_id=requester.id,
        user_id=new_user.id,
        role=MembershipRole.MEMBER,
    )

    with pytest.raises(DuplicateEntityError):
        await use_case.execute(command)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        memberships = await uow.memberships.list_by_organization(organization.id)

        user_memberships = [
            membership
            for membership in memberships
            if membership.user_id == new_user.id
        ]

        assert len(user_memberships) == 1


@pytest.mark.integration
async def test_member_cannot_add_another_member(
    session_factory,
) -> None:
    requester, organization = await create_organization_with_owner(
        session_factory,
        requester_role=MembershipRole.MEMBER,
    )
    new_user = User(
        email=f"unauthorized-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(new_user)
        await uow.commit()

    use_case = AddMember(SqlAlchemyUnitOfWork(session_factory))
    command = AddMemberCommand(
        organization_id=organization.id,
        requester_id=requester.id,
        user_id=new_user.id,
        role=MembershipRole.MEMBER,
    )

    with pytest.raises(PermissionDeniedError):
        await use_case.execute(command)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_user_and_organization(
            new_user.id,
            organization.id,
        )

        assert persisted is None
