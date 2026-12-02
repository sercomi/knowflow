from uuid import uuid4

import pytest

from knowflow.domain.entities.document import Document
from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.domain.entities.organization import Organization
from knowflow.domain.entities.user import User
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_test_data(session_factory):
    organization = Organization(name=f"Organization-{uuid4()}")
    user = User(
        email=f"user-{uuid4()}@example.com",
        hashed_password="hashed-password",
    )
    document = Document(
        organization_id=organization.id,
        name="Technical documentation",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.users.create(user)
        await uow.documents.create(document)
        await uow.commit()

    return organization, user, document


def make_version(
    document: Document,
    user: User,
    version_number: int = 1,
) -> DocumentVersion:
    return DocumentVersion(
        document_id=document.id,
        organization_id=document.organization_id,
        version_number=version_number,
        storage_key=str(uuid4()),
        original_filename=f"document-v{version_number}.pdf",
        content_type="application/pdf",
        size_bytes=1024,
        checksum_sha256=uuid4().hex + uuid4().hex,
        created_by=user.id,
    )


@pytest.mark.integration
async def test_create_and_get_version(session_factory) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.get_by_id(
            version.id,
            organization.id,
        )

        assert result is not None
        assert result.id == version.id
        assert result.document_id == document.id
        assert result.version_number == 1
        assert result.checksum_sha256 == version.checksum_sha256


@pytest.mark.integration
async def test_get_version_is_tenant_scoped(session_factory) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.get_by_id(
            version.id,
            uuid4(),
        )

        assert result is None


@pytest.mark.integration
async def test_get_by_checksum_is_tenant_scoped(session_factory) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.get_by_checksum(
            organization.id,
            version.checksum_sha256,
        )

        assert result is not None
        assert result.id == version.id

        other_tenant_result = await uow.document_versions.get_by_checksum(
            uuid4(),
            version.checksum_sha256,
        )

        assert other_tenant_result is None


@pytest.mark.integration
async def test_get_by_checksum_is_case_insensitive(session_factory) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.get_by_checksum(
            organization.id,
            version.checksum_sha256.upper(),
        )

        assert result is not None
        assert result.id == version.id


@pytest.mark.integration
async def test_list_by_document_returns_versions_descending(
    session_factory,
) -> None:
    organization, user, document = await create_test_data(session_factory)

    versions = [
        make_version(document, user, version_number=index) for index in range(1, 4)
    ]

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        for version in versions:
            await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.list_by_document(
            document.id,
            organization.id,
        )

        assert [version.version_number for version in result] == [3, 2, 1]


@pytest.mark.integration
async def test_list_by_document_does_not_return_versions_from_another_tenant(
    session_factory,
) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.list_by_document(
            document.id,
            uuid4(),
        )

        assert result == []


@pytest.mark.integration
async def test_list_by_document_does_not_return_versions_of_inactive_document(
    session_factory,
) -> None:
    organization, user, document = await create_test_data(session_factory)
    version = make_version(document, user)

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(version)
        await uow.commit()

    document.is_active = False

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.update(document, organization.id)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.document_versions.list_by_document(
            document.id,
            organization.id,
        )

        assert result == []
