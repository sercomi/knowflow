from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.infrastructure.database.models import OrganizationModel
from knowflow.infrastructure.database.repositories import (
    SqlAlchemyDocumentChunkRepository,
)
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork


@pytest.mark.integration
async def test_unit_of_work_commit(
    session_factory: async_sessionmaker,
) -> None:
    organization = Organization(name="KnowFlow")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.commit()

    async with session_factory() as session:
        result = await session.scalar(
            select(OrganizationModel).where(OrganizationModel.id == organization.id)
        )

        assert result is not None
        assert result.name == "KnowFlow"


@pytest.mark.integration
async def test_unit_of_work_rollback(
    session_factory: async_sessionmaker,
) -> None:
    organization = Organization(name="Rollback organization")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)

    async with session_factory() as session:
        result = await session.scalar(
            select(OrganizationModel).where(OrganizationModel.id == organization.id)
        )

        assert result is None


@pytest.mark.integration
async def test_unit_of_work_rollback_on_exception(
    session_factory: async_sessionmaker,
) -> None:
    organization = Organization(name="Exception organization")

    with pytest.raises(RuntimeError, match="Simulated failure"):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await uow.organizations.create(organization)
            raise RuntimeError("Simulated failure")

    async with session_factory() as session:
        result = await session.scalar(
            select(OrganizationModel).where(OrganizationModel.id == organization.id)
        )

        assert result is None


@pytest.mark.integration
async def test_unit_of_work_persists_multiple_repositories(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user = User(
        email=f"test-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name="Test Organization")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(user)
        await uow.organizations.create(organization)

        membership = Membership(
            user_id=user.id,
            organization_id=organization.id,
            role=MembershipRole.OWNER,
        )
        await uow.memberships.create(membership)

        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        persisted_user = await uow.users.get_by_id(user.id)
        persisted_organization = await uow.organizations.get_by_id(organization.id)
        persisted_membership = await uow.memberships.get_by_id(
            membership.id,
            organization.id,
        )

        assert persisted_user is not None
        assert persisted_organization is not None
        assert persisted_membership is not None


@pytest.mark.asyncio
async def test_unit_of_work_rolls_back_uncommitted_changes_after_commit(
    session_factory,
) -> None:
    organization = Organization(name="Initial name")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.commit()

        organization.name = "Updated name"
        await uow.organizations.update(organization)

    async with session_factory() as session:
        result = await session.execute(
            select(OrganizationModel).where(OrganizationModel.id == organization.id)
        )
        persisted_organization = result.scalar_one()

    assert persisted_organization.name == "Initial name"


@pytest.mark.asyncio
async def test_unit_of_work_rolls_back_when_exception_occurs_after_commit(
    session_factory,
) -> None:
    organization = Organization(name="Initial name")

    with pytest.raises(RuntimeError, match="Unexpected error"):
        async with SqlAlchemyUnitOfWork(session_factory) as uow:
            await uow.organizations.create(organization)
            await uow.commit()

            organization.name = "Updated name"
            await uow.organizations.update(organization)

            raise RuntimeError("Unexpected error")

    async with session_factory() as session:
        result = await session.execute(
            select(OrganizationModel).where(OrganizationModel.id == organization.id)
        )
        persisted_organization = result.scalar_one()

    assert persisted_organization.name == "Initial name"


@pytest.mark.integration
async def test_unit_of_work_initializes_document_chunk_repository(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        assert isinstance(
            uow.document_chunks,
            SqlAlchemyDocumentChunkRepository,
        )
