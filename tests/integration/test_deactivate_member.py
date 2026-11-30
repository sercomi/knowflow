from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.use_cases.organizations.deactivate_member import (
    DeactivateMember,
    DeactivateMemberCommand,
)
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import (
    BusinessRuleViolationError,
    PermissionDeniedError,
)
from knowflow.infrastructure.database.models import UserModel
from knowflow.infrastructure.database.models.membership import MembershipModel
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_organization_with_owner(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[Organization, User, Membership]:
    owner = User(
        email=f"{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name="Test organization")
    membership = Membership(
        user_id=owner.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )

    async with session_factory() as session:
        session.add_all(
            [
                UserModel(
                    id=owner.id,
                    email=owner.email,
                    hashed_password=owner.hashed_password,
                    is_active=owner.is_active,
                ),
            ]
        )
        from knowflow.infrastructure.database.models.organization import (
            OrganizationModel,
        )

        session.add(
            OrganizationModel(
                id=organization.id,
                name=organization.name,
                is_active=organization.is_active,
            )
        )
        session.add(
            MembershipModel(
                id=membership.id,
                user_id=membership.user_id,
                organization_id=membership.organization_id,
                role=membership.role,
                is_active=membership.is_active,
            )
        )
        await session.commit()

    return organization, owner, membership


async def test_owner_can_deactivate_member(session_factory):
    organization, owner, owner_membership = await create_organization_with_owner(
        session_factory
    )
    member = User(
        email=f"{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    membership = Membership(
        user_id=member.id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    async with session_factory() as session:
        session.add(
            UserModel(
                id=member.id,
                email=member.email,
                hashed_password=member.hashed_password,
            )
        )
        session.add(
            MembershipModel(
                id=membership.id,
                user_id=membership.user_id,
                organization_id=membership.organization_id,
                role=membership.role,
            )
        )
        await session.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await DeactivateMember(uow).execute(
            DeactivateMemberCommand(
                organization.id,
                owner.id,
                membership.id,
            )
        )

    assert result.is_active is False

    async with session_factory() as session:
        persisted = await session.get(MembershipModel, membership.id)

    assert persisted is not None
    assert persisted.is_active is False


async def test_owner_cannot_deactivate_last_owner(session_factory):
    organization, owner, membership = await create_organization_with_owner(
        session_factory
    )

    with pytest.raises(BusinessRuleViolationError):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await DeactivateMember(uow).execute(
                DeactivateMemberCommand(
                    organization.id,
                    owner.id,
                    membership.id,
                )
            )

    async with session_factory() as session:
        persisted = await session.get(MembershipModel, membership.id)

    assert persisted is not None
    assert persisted.is_active is True


async def test_owner_can_deactivate_another_owner_when_two_exist(
    session_factory,
):
    organization, owner, _ = await create_organization_with_owner(session_factory)
    second_owner = User(
        email=f"{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    second_membership = Membership(
        user_id=second_owner.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )

    async with session_factory() as session:
        session.add(
            UserModel(
                id=second_owner.id,
                email=second_owner.email,
                hashed_password=second_owner.hashed_password,
            )
        )
        session.add(
            MembershipModel(
                id=second_membership.id,
                user_id=second_membership.user_id,
                organization_id=second_membership.organization_id,
                role=second_membership.role,
            )
        )
        await session.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await DeactivateMember(uow).execute(
            DeactivateMemberCommand(
                organization.id,
                owner.id,
                second_membership.id,
            )
        )

    assert result.is_active is False

    async with session_factory() as session:
        persisted_target = await session.get(MembershipModel, second_membership.id)
        result = await session.execute(
            select(MembershipModel).where(
                MembershipModel.organization_id == organization.id,
                MembershipModel.user_id == owner.id,
            )
        )
    persisted_owner = result.scalar_one_or_none()

    assert persisted_target is not None
    assert persisted_target.is_active is False
    assert persisted_owner is not None
    assert persisted_owner.is_active is True


async def test_admin_cannot_deactivate_owner(session_factory):
    organization, owner, owner_membership = await create_organization_with_owner(
        session_factory
    )
    admin = User(
        email=f"{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    admin_membership = Membership(
        user_id=admin.id,
        organization_id=organization.id,
        role=MembershipRole.ADMIN,
    )

    async with session_factory() as session:
        session.add(
            UserModel(
                id=admin.id,
                email=admin.email,
                hashed_password=admin.hashed_password,
            )
        )
        session.add(
            MembershipModel(
                id=admin_membership.id,
                user_id=admin_membership.user_id,
                organization_id=admin_membership.organization_id,
                role=admin_membership.role,
            )
        )
        await session.commit()

    with pytest.raises(PermissionDeniedError):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await DeactivateMember(uow).execute(
                DeactivateMemberCommand(
                    organization.id,
                    admin.id,
                    owner_membership.id,
                )
            )

    async with session_factory() as session:
        persisted = await session.get(MembershipModel, owner_membership.id)

    assert persisted is not None
    assert persisted.is_active is True
