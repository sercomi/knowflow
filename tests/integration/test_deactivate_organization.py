from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.use_cases.organizations.deactivate_organization import (
    DeactivateOrganization,
    DeactivateOrganizationCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    PermissionDeniedError,
)
from knowflow.infrastructure.database.models.membership import MembershipModel
from knowflow.infrastructure.database.models.organization import OrganizationModel
from knowflow.infrastructure.database.models.user import UserModel
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_organization_with_owner(
    session_factory: async_sessionmaker[AsyncSession],
    role: MembershipRole = MembershipRole.OWNER,
) -> tuple[Organization, User, Membership]:
    user = User(
        email=f"{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name="Test organization")
    membership = Membership(
        user_id=user.id,
        organization_id=organization.id,
        role=role,
    )

    async with session_factory() as session:
        session.add_all(
            [
                UserModel(
                    id=user.id,
                    email=user.email,
                    hashed_password=user.hashed_password,
                    is_active=user.is_active,
                ),
                OrganizationModel(
                    id=organization.id,
                    name=organization.name,
                    is_active=organization.is_active,
                ),
                MembershipModel(
                    id=membership.id,
                    user_id=membership.user_id,
                    organization_id=membership.organization_id,
                    role=membership.role,
                    is_active=membership.is_active,
                ),
            ]
        )
        await session.commit()

    return organization, user, membership


async def test_owner_can_deactivate_organization(session_factory):
    organization, owner, _ = await create_organization_with_owner(session_factory)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(
                organization_id=organization.id,
                requester_id=owner.id,
            )
        )

    assert result.is_active is False

    async with session_factory() as session:
        persisted = await session.get(OrganizationModel, organization.id)

    assert persisted is not None
    assert persisted.is_active is False


async def test_admin_cannot_deactivate_organization(session_factory):
    organization, admin, _ = await create_organization_with_owner(
        session_factory,
        role=MembershipRole.ADMIN,
    )

    with pytest.raises(PermissionDeniedError):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await DeactivateOrganization(uow).execute(
                DeactivateOrganizationCommand(
                    organization_id=organization.id,
                    requester_id=admin.id,
                )
            )

    async with session_factory() as session:
        persisted = await session.get(OrganizationModel, organization.id)

    assert persisted is not None
    assert persisted.is_active is True


async def test_member_cannot_deactivate_organization(session_factory):
    organization, member, _ = await create_organization_with_owner(
        session_factory,
        role=MembershipRole.MEMBER,
    )

    with pytest.raises(PermissionDeniedError):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await DeactivateOrganization(uow).execute(
                DeactivateOrganizationCommand(
                    organization_id=organization.id,
                    requester_id=member.id,
                )
            )

    async with session_factory() as session:
        persisted = await session.get(OrganizationModel, organization.id)

    assert persisted is not None
    assert persisted.is_active is True


async def test_deactivated_organization_cannot_be_deactivated_again(
    session_factory,
):
    organization, owner, _ = await create_organization_with_owner(session_factory)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await DeactivateOrganization(uow).execute(
            DeactivateOrganizationCommand(organization.id, owner.id)
        )

    with pytest.raises(BusinessRuleViolationError):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await DeactivateOrganization(uow).execute(
                DeactivateOrganizationCommand(organization.id, owner.id)
            )

    async with session_factory() as session:
        persisted = await session.get(OrganizationModel, organization.id)

    assert persisted is not None
    assert persisted.is_active is False
