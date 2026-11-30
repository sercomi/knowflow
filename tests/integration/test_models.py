from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.infrastructure.database.models import (
    MembershipModel,
    OrganizationModel,
    UserModel,
)


@pytest.fixture
async def user(session: AsyncSession) -> UserModel:
    entity = UserModel(
        email=f"{uuid4().hex}@example.com",
        hashed_password="hashed-password",
    )
    session.add(entity)
    await session.flush()
    return entity


@pytest.fixture
async def organization(session: AsyncSession) -> OrganizationModel:
    entity = OrganizationModel(name="Acme")
    session.add(entity)
    await session.flush()
    return entity


async def test_create_user(
    session: AsyncSession,
    user: UserModel,
) -> None:
    result = await session.scalar(select(UserModel).where(UserModel.id == user.id))

    assert result is not None
    assert result.email == user.email
    assert result.is_active is True


async def test_create_organization(
    session: AsyncSession,
    organization: OrganizationModel,
) -> None:
    result = await session.scalar(
        select(OrganizationModel).where(OrganizationModel.id == organization.id)
    )

    assert result is not None
    assert result.name == "Acme"
    assert result.is_active is True


async def test_create_membership(
    session: AsyncSession,
    user: UserModel,
    organization: OrganizationModel,
) -> None:
    membership = MembershipModel(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )
    session.add(membership)
    await session.flush()

    result = await session.scalar(
        select(MembershipModel).where(MembershipModel.id == membership.id)
    )

    assert result is not None
    assert result.user_id == user.id
    assert result.organization_id == organization.id
    assert result.role == MembershipRole.OWNER


async def test_user_email_must_be_unique(
    session: AsyncSession,
    user: UserModel,
) -> None:
    duplicate = UserModel(
        email=user.email,
        hashed_password="another-hash",
    )
    session.add(duplicate)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


async def test_user_email_must_be_normalized(
    session: AsyncSession,
) -> None:
    entity = UserModel(
        email=" User@Example.com ",
        hashed_password="hashed-password",
    )
    session.add(entity)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


async def test_membership_must_be_unique(
    session: AsyncSession,
    user: UserModel,
    organization: OrganizationModel,
) -> None:
    first = MembershipModel(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.OWNER,
    )
    second = MembershipModel(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    session.add_all([first, second])

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


async def test_membership_requires_existing_user(
    session: AsyncSession,
    organization: OrganizationModel,
) -> None:
    membership = MembershipModel(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )
    session.add(membership)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()


async def test_membership_requires_existing_organization(
    session: AsyncSession,
    user: UserModel,
) -> None:
    membership = MembershipModel(
        user_id=user.id,
        organization_id=uuid4(),
        role=MembershipRole.MEMBER,
    )
    session.add(membership)

    with pytest.raises(IntegrityError):
        await session.flush()

    await session.rollback()
