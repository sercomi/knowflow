from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.documents.list_documents import ListDocuments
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


@pytest.fixture
def authorized_context(uow):
    organization = Organization(name="Acme")
    requester_id = uuid4()

    membership = Membership(
        user_id=requester_id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership

    return organization, requester_id


@pytest.mark.asyncio
async def test_list_documents_returns_dtos(uow, authorized_context) -> None:
    organization, requester_id = authorized_context

    documents = [
        Document(
            organization_id=organization.id,
            name="Architecture",
        ),
        Document(
            organization_id=organization.id,
            name="Technical specification",
        ),
    ]

    uow.documents.list_by_organization.return_value = documents

    use_case = ListDocuments(uow)

    result = await use_case.execute(
        organization_id=organization.id,
        requester_id=requester_id,
    )

    assert len(result) == 2
    assert result[0].name == "Architecture"
    assert result[1].name == "Technical specification"

    uow.documents.list_by_organization.assert_awaited_once_with(
        organization.id,
        offset=0,
        limit=20,
    )


@pytest.mark.asyncio
async def test_list_documents_applies_pagination(
    uow,
    authorized_context,
) -> None:
    organization, requester_id = authorized_context
    uow.documents.list_by_organization.return_value = []

    use_case = ListDocuments(uow)

    await use_case.execute(
        organization_id=organization.id,
        requester_id=requester_id,
        offset=10,
        limit=5,
    )

    uow.documents.list_by_organization.assert_awaited_once_with(
        organization.id,
        offset=10,
        limit=5,
    )


@pytest.mark.asyncio
async def test_list_documents_rejects_inactive_organization(uow) -> None:
    organization = Organization(name="Acme")
    organization.is_active = False
    uow.organizations.get_by_id.return_value = organization

    use_case = ListDocuments(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization.id,
            requester_id=uuid4(),
        )

    uow.memberships.get_by_user_and_organization.assert_not_called()
    uow.documents.list_by_organization.assert_not_called()


@pytest.mark.asyncio
async def test_list_documents_rejects_missing_membership(uow) -> None:
    organization = Organization(name="Acme")
    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = ListDocuments(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization.id,
            requester_id=uuid4(),
        )

    uow.documents.list_by_organization.assert_not_called()


@pytest.mark.asyncio
async def test_list_documents_rejects_inactive_membership(uow) -> None:
    organization = Organization(name="Acme")
    requester_id = uuid4()

    membership = Membership(
        user_id=requester_id,
        organization_id=organization.id,
        role=MembershipRole.MEMBER,
        is_active=False,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership

    use_case = ListDocuments(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            organization_id=organization.id,
            requester_id=requester_id,
        )

    uow.documents.list_by_organization.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offset", "limit"),
    [
        (-1, 10),
        (0, 0),
        (0, 101),
        (0, -1),
    ],
)
async def test_list_documents_rejects_invalid_pagination(
    uow,
    authorized_context,
    offset: int,
    limit: int,
) -> None:
    organization, requester_id = authorized_context
    use_case = ListDocuments(uow)

    with pytest.raises(ValueError):
        await use_case.execute(
            organization_id=organization.id,
            requester_id=requester_id,
            offset=offset,
            limit=limit,
        )

    uow.organizations.get_by_id.assert_not_called()
