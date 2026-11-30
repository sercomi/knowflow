from uuid import uuid4

import pytest

from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_membership(session_factory, organization_id):
    user = User(
        email=f"user-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    membership = Membership(
        user_id=user.id,
        organization_id=organization_id,
        role=MembershipRole.MEMBER,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(user)
        await uow.memberships.create(membership)
        await uow.commit()

    return membership


@pytest.mark.integration
async def test_get_by_id_does_not_return_membership_from_another_organization(
    session_factory,
) -> None:
    organization_a = Organization(name=f"Organization-A-{uuid4()}")
    organization_b = Organization(name=f"Organization-B-{uuid4()}")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization_a)
        await uow.organizations.create(organization_b)
        await uow.commit()

    membership = await create_membership(session_factory, organization_b.id)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.memberships.get_by_id(
            membership.id,
            organization_a.id,
        )

        assert result is None

        result = await uow.memberships.get_by_id(
            membership.id,
            organization_b.id,
        )

        assert result is not None
        assert result.id == membership.id
        assert result.organization_id == organization_b.id


@pytest.mark.integration
async def test_update_does_not_modify_membership_from_another_organization(
    session_factory,
) -> None:
    organization_a = Organization(name=f"Organization-A-{uuid4()}")
    organization_b = Organization(name=f"Organization-B-{uuid4()}")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization_a)
        await uow.organizations.create(organization_b)
        await uow.commit()

    membership = await create_membership(session_factory, organization_b.id)

    membership.role = MembershipRole.ADMIN
    membership.is_active = False

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        with pytest.raises(EntityNotFoundError):
            await uow.memberships.update(
                membership,
                organization_a.id,
            )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted = await uow.memberships.get_by_id(
            membership.id,
            organization_b.id,
        )

        assert persisted is not None
        assert persisted.role == MembershipRole.MEMBER
        assert persisted.is_active is True
