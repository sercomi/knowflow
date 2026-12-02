from uuid import uuid4

import pytest

from knowflow.domain.entities.document import Document
from knowflow.domain.entities.organization import Organization
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.unit_of_work import (
    SqlAlchemyUnitOfWork,
)


async def create_organization(session_factory) -> Organization:
    organization = Organization(name=f"Organization-{uuid4()}")

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.commit()

    return organization


@pytest.mark.integration
async def test_create_and_get_document(session_factory) -> None:
    organization = await create_organization(session_factory)
    document = Document(
        organization_id=organization.id,
        name="Architecture",
        description="Architecture documentation",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id(
            document.id,
            organization.id,
        )

        assert result is not None
        assert result.id == document.id
        assert result.organization_id == organization.id
        assert result.name == "Architecture"
        assert result.description == "Architecture documentation"


@pytest.mark.integration
async def test_get_document_does_not_return_document_from_another_organization(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)
    other_organization = await create_organization(session_factory)

    document = Document(
        organization_id=organization.id,
        name="Private document",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id(
            document.id,
            other_organization.id,
        )

        assert result is None


@pytest.mark.integration
async def test_get_document_does_not_return_inactive_document(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)
    document = Document(
        organization_id=organization.id,
        name="Inactive document",
        is_active=False,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id(
            document.id,
            organization.id,
        )

        assert result is None


@pytest.mark.integration
async def test_list_by_organization_returns_only_active_documents(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)

    active_document = Document(
        organization_id=organization.id,
        name="Active",
    )
    inactive_document = Document(
        organization_id=organization.id,
        name="Inactive",
        is_active=False,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(active_document)
        await uow.documents.create(inactive_document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.list_by_organization(
            organization.id,
            offset=0,
            limit=10,
        )

        assert len(result) == 1
        assert result[0].id == active_document.id


@pytest.mark.integration
async def test_list_by_organization_is_tenant_scoped(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)
    other_organization = await create_organization(session_factory)

    document = Document(
        organization_id=organization.id,
        name="Tenant document",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.list_by_organization(
            other_organization.id,
            offset=0,
            limit=10,
        )

        assert result == []


@pytest.mark.integration
async def test_list_by_organization_applies_pagination(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)

    documents = [
        Document(
            organization_id=organization.id,
            name=f"Document {index}",
        )
        for index in range(3)
    ]

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        for document in documents:
            await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        all_documents = await uow.documents.list_by_organization(
            organization.id,
            offset=0,
            limit=10,
        )

        paginated = await uow.documents.list_by_organization(
            organization.id,
            offset=1,
            limit=1,
        )

        assert len(all_documents) == 3
        assert len(paginated) == 1
        assert paginated[0].id == all_documents[1].id


@pytest.mark.integration
async def test_update_document(session_factory) -> None:
    organization = await create_organization(session_factory)
    document = Document(
        organization_id=organization.id,
        name="Original",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    document.name = "Updated"

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.update(document, organization.id)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id(
            document.id,
            organization.id,
        )

        assert result is not None
        assert result.name == "Updated"


@pytest.mark.integration
async def test_update_document_from_another_organization_raises(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)
    other_organization = await create_organization(session_factory)

    document = Document(
        organization_id=organization.id,
        name="Private",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    document.name = "Modified"

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        with pytest.raises(EntityNotFoundError):
            await uow.documents.update(
                document,
                other_organization.id,
            )


@pytest.mark.integration
async def test_update_inactive_document_raises(
    session_factory,
) -> None:
    organization = await create_organization(session_factory)
    document = Document(
        organization_id=organization.id,
        name="Inactive",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(document)
        await uow.commit()

    document.is_active = False

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.update(document, organization.id)
        await uow.commit()

    document.name = "Modified"

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        with pytest.raises(EntityNotFoundError):
            await uow.documents.update(document, organization.id)


@pytest.mark.asyncio
async def test_get_by_id_including_inactive_returns_inactive_document(
    session_factory,
):
    organization = Organization(name="Test organization")
    document = Document(
        organization_id=organization.id,
        name="inactive.txt",
        is_active=False,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id_including_inactive(
            document.id,
            organization.id,
        )

    assert result is not None
    assert result.id == document.id
    assert result.is_active is False


@pytest.mark.asyncio
async def test_get_by_id_including_inactive_is_tenant_scoped(
    session_factory,
):
    organization = Organization(name="Test organization")
    another_organization = Organization(name="Another organization")
    document = Document(
        organization_id=organization.id,
        name="document.txt",
        is_active=False,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.organizations.create(organization)
        await uow.organizations.create(another_organization)
        await uow.documents.create(document)
        await uow.commit()

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        result = await uow.documents.get_by_id_including_inactive(
            document.id,
            another_organization.id,
        )

    assert result is None
