from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.infrastructure.database.models import (
    DocumentModel,
    DocumentVersionModel,
)
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork


async def create_user_and_organization(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[User, Organization]:
    user = User(
        email=f"user-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    organization = Organization(name=f"Organization-{uuid4()}")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.users.create(user)
        await uow.organizations.create(organization)
        await uow.commit()

    return user, organization


async def create_document(
    session_factory: async_sessionmaker[AsyncSession],
    organization_id,
) -> DocumentModel:
    document = DocumentModel(
        organization_id=organization_id,
        name="Test document",
    )

    async with session_factory() as session:
        session.add(document)
        await session.commit()

    return document


def create_document_version(
    *,
    document_id,
    organization_id,
    created_by,
    version_number: int = 1,
    checksum: str | None = None,
    storage_key: str | None = None,
) -> DocumentVersionModel:
    return DocumentVersionModel(
        document_id=document_id,
        organization_id=organization_id,
        version_number=version_number,
        storage_key=storage_key or f"documents/{uuid4()}.pdf",
        original_filename="document.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256=checksum or uuid4().hex + uuid4().hex,
        created_by=created_by,
    )


@pytest.mark.integration
async def test_create_document_and_version(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user, organization = await create_user_and_organization(session_factory)

    document = await create_document(session_factory, organization.id)

    version = create_document_version(
        document_id=document.id,
        organization_id=organization.id,
        created_by=user.id,
    )

    async with session_factory() as session:
        session.add(version)
        await session.commit()

    async with session_factory() as session:
        persisted_document = await session.get(DocumentModel, document.id)
        persisted_version = await session.get(DocumentVersionModel, version.id)

        assert persisted_document is not None
        assert persisted_document.organization_id == organization.id
        assert persisted_document.name == "Test document"

        assert persisted_version is not None
        assert persisted_version.document_id == document.id
        assert persisted_version.organization_id == organization.id
        assert persisted_version.created_by == user.id
        assert persisted_version.version_number == 1


@pytest.mark.integration
async def test_document_version_cannot_belong_to_another_organization(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user, organization_a = await create_user_and_organization(session_factory)
    _, organization_b = await create_user_and_organization(session_factory)

    document = await create_document(session_factory, organization_a.id)

    version = create_document_version(
        document_id=document.id,
        organization_id=organization_b.id,
        created_by=user.id,
    )

    async with session_factory() as session:
        session.add(version)

        with pytest.raises(IntegrityError):
            await session.commit()

        await session.rollback()


@pytest.mark.integration
async def test_document_version_checksum_is_unique_per_organization(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user, organization = await create_user_and_organization(session_factory)

    document_a = await create_document(session_factory, organization.id)
    document_b = await create_document(session_factory, organization.id)

    checksum = "a" * 64

    version_a = create_document_version(
        document_id=document_a.id,
        organization_id=organization.id,
        created_by=user.id,
        checksum=checksum,
    )
    version_b = create_document_version(
        document_id=document_b.id,
        organization_id=organization.id,
        created_by=user.id,
        checksum=checksum,
    )

    async with session_factory() as session:
        session.add(version_a)
        await session.commit()

    async with session_factory() as session:
        session.add(version_b)

        with pytest.raises(IntegrityError):
            await session.commit()

        await session.rollback()


@pytest.mark.integration
async def test_document_version_number_is_unique_per_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user, organization = await create_user_and_organization(session_factory)
    document = await create_document(session_factory, organization.id)

    version_a = create_document_version(
        document_id=document.id,
        organization_id=organization.id,
        created_by=user.id,
        version_number=1,
    )
    version_b = create_document_version(
        document_id=document.id,
        organization_id=organization.id,
        created_by=user.id,
        version_number=1,
    )

    async with session_factory() as session:
        session.add(version_a)
        await session.commit()

    async with session_factory() as session:
        session.add(version_b)

        with pytest.raises(IntegrityError):
            await session.commit()

        await session.rollback()


@pytest.mark.integration
async def test_document_version_storage_key_is_unique(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    user, organization = await create_user_and_organization(session_factory)

    document_a = await create_document(session_factory, organization.id)
    document_b = await create_document(session_factory, organization.id)

    storage_key = f"documents/{uuid4()}-shared.pdf"

    version_a = create_document_version(
        document_id=document_a.id,
        organization_id=organization.id,
        created_by=user.id,
        storage_key=storage_key,
    )
    version_b = create_document_version(
        document_id=document_b.id,
        organization_id=organization.id,
        created_by=user.id,
        storage_key=storage_key,
    )

    async with session_factory() as session:
        session.add(version_a)
        await session.commit()

    async with session_factory() as session:
        session.add(version_b)

        with pytest.raises(IntegrityError):
            await session.commit()

        await session.rollback()
