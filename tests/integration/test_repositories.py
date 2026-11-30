from uuid import uuid4

import pytest

from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyMembershipRepository,
    SqlAlchemyOrganizationRepository,
    SqlAlchemyUserRepository,
)


@pytest.mark.integration
async def test_user_repository(
    session_factory,
) -> None:
    async with session_factory() as session:
        repository = SqlAlchemyUserRepository(session)

        user = User(
            email=f"{uuid4().hex}@example.com",
            hashed_password="hashed-password",
        )

        await session.begin()
        await repository.create(user)
        await session.flush()

        result = await repository.get_by_id(user.id)
        assert result is not None
        assert result.email == user.email

        result = await repository.get_by_email(user.email)
        assert result is not None
        assert result.id == user.id

        await session.rollback()


@pytest.mark.integration
async def test_organization_repository(
    session_factory,
) -> None:
    async with session_factory() as session:
        repository = SqlAlchemyOrganizationRepository(session)

        organization = Organization(name="KnowFlow")

        await session.begin()
        await repository.create(organization)

        result = await repository.get_by_id(organization.id)
        assert result is not None
        assert result.name == "KnowFlow"

        locked = await repository.get_by_id_for_update(organization.id)
        assert locked is not None
        assert locked.id == organization.id

        organization.is_active = False
        await repository.update(organization)

        result = await repository.get_by_id(organization.id)
        assert result is not None
        assert result.is_active is False

        await session.rollback()


@pytest.mark.integration
async def test_membership_repository(
    session_factory,
) -> None:
    async with session_factory() as session:
        users = SqlAlchemyUserRepository(session)
        organizations = SqlAlchemyOrganizationRepository(session)
        memberships = SqlAlchemyMembershipRepository(session)

        user = User(
            email=f"{uuid4().hex}@example.com",
            hashed_password="hashed-password",
        )
        organization = Organization(name="KnowFlow")

        await session.begin()
        await users.create(user)
        await organizations.create(organization)

        membership = Membership(
            user_id=user.id,
            organization_id=organization.id,
            role=MembershipRole.OWNER,
        )

        await memberships.create(membership)

        result = await memberships.get_by_id(
            membership.id,
            organization.id,
        )
        assert result is not None
        assert result.role == MembershipRole.OWNER

        result = await memberships.get_by_user_and_organization(
            user.id,
            organization.id,
        )
        assert result is not None
        assert result.id == membership.id

        result = await memberships.list_by_organization(organization.id)
        assert len(result) == 1
        assert result[0].id == membership.id

        count = await memberships.count_active_owners(organization.id)
        assert count == 1

        membership.is_active = False
        await memberships.update(membership, organization.id)

        count = await memberships.count_active_owners(organization.id)
        assert count == 0

        await session.rollback()
