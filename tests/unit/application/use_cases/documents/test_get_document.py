from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.documents.get_document import GetDocument
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


@pytest.fixture
def uow():
    uow = AsyncMock()
    uow.__aenter__.return_value = uow
    uow.__aexit__.return_value = False

    uow.organizations = AsyncMock()
    uow.memberships = AsyncMock()
    uow.documents = AsyncMock()

    return uow


@pytest.mark.asyncio
async def test_get_document_returns_dto(uow) -> None:
    organization_id = uuid4()
    requester_id = uuid4()

    organization = Organization(name="Acme")
    organization.id = organization_id

    membership = Membership(
        user_id=requester_id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    document = Document(
        organization_id=organization.id,
        name="Architecture",
        description="Architecture documentation",
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.documents.get_by_id.return_value = document

    use_case = GetDocument(uow)

    result = await use_case.execute(
        document_id=document.id,
        organization_id=organization_id,
        requester_id=requester_id,
    )

    uow.documents.get_by_id.assert_awaited_once_with(
        document.id,
        organization_id,
    )
    assert result.id == document.id
    assert result.name == "Architecture"
    assert result.description == "Architecture documentation"


@pytest.mark.asyncio
async def test_get_document_rejects_inactive_organization(uow) -> None:
    organization = Organization(name="Acme")
    organization.is_active = False
    uow.organizations.get_by_id.return_value = organization

    use_case = GetDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=uuid4(),
            organization_id=organization.id,
            requester_id=uuid4(),
        )

    uow.memberships.get_by_user_and_organization.assert_not_called()
    uow.documents.get_by_id.assert_not_called()


@pytest.mark.asyncio
async def test_get_document_rejects_missing_membership(uow) -> None:
    organization = Organization(name="Acme")
    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = GetDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=uuid4(),
            organization_id=organization.id,
            requester_id=uuid4(),
        )

    uow.documents.get_by_id.assert_not_called()


@pytest.mark.asyncio
async def test_get_document_rejects_inactive_membership(uow) -> None:
    organization = Organization(name="Acme")
    membership = Membership(
        user_id=uuid4(),
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
        is_active=False,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership

    use_case = GetDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=uuid4(),
            organization_id=organization.id,
            requester_id=membership.user_id,
        )

    uow.documents.get_by_id.assert_not_called()


@pytest.mark.asyncio
async def test_get_document_rejects_missing_document(uow) -> None:
    organization = Organization(name="Acme")
    requester_id = uuid4()

    membership = Membership(
        user_id=requester_id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.documents.get_by_id.return_value = None

    use_case = GetDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=uuid4(),
            organization_id=organization.id,
            requester_id=requester_id,
        )
