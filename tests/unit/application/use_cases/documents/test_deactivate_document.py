from datetime import UTC
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.documents.deactivate_document import (
    DeactivateDocument,
)
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


@pytest.fixture
def uow() -> AsyncMock:
    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def context(uow: AsyncMock) -> dict:
    organization_id = uuid4()
    requester_id = uuid4()

    organization = Organization(name="Test organization")
    organization.id = organization_id

    membership = Membership(
        user_id=requester_id,
        organization_id=organization_id,
        role=MembershipRole.ADMIN,
    )

    document = Document(
        organization_id=organization_id,
        name="Technical documentation",
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.documents.get_by_id.return_value = document

    return {
        "organization_id": organization_id,
        "requester_id": requester_id,
        "document": document,
    }


@pytest.mark.asyncio
async def test_deactivate_document(
    uow: AsyncMock,
    context: dict,
) -> None:
    use_case = DeactivateDocument(uow)

    await use_case.execute(
        document_id=context["document"].id,
        organization_id=context["organization_id"],
        requester_id=context["requester_id"],
    )

    assert context["document"].is_active is False
    assert context["document"].updated_at.tzinfo == UTC

    uow.documents.update.assert_awaited_once_with(
        context["document"],
        context["organization_id"],
    )
    uow.commit.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [MembershipRole.OWNER, MembershipRole.ADMIN],
)
async def test_owner_and_admin_can_deactivate_document(
    uow: AsyncMock,
    context: dict,
    role: MembershipRole,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value.role = role

    use_case = DeactivateDocument(uow)

    await use_case.execute(
        document_id=context["document"].id,
        organization_id=context["organization_id"],
        requester_id=context["requester_id"],
    )

    uow.documents.update.assert_awaited_once()


@pytest.mark.asyncio
async def test_member_cannot_deactivate_document(
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value.role = (
        MembershipRole.MEMBER
    )

    use_case = DeactivateDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=context["document"].id,
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
        )

    uow.documents.get_by_id.assert_not_awaited()
    uow.documents.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_membership_cannot_deactivate_document(
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value.is_active = False

    use_case = DeactivateDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=context["document"].id,
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
        )

    uow.documents.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_inactive_organization_cannot_deactivate_document(
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.organizations.get_by_id.return_value.is_active = False

    use_case = DeactivateDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=context["document"].id,
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
        )

    uow.memberships.get_by_user_and_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_document_cannot_be_deactivated(
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.documents.get_by_id.return_value = None

    use_case = DeactivateDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=uuid4(),
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
        )

    uow.documents.update.assert_not_awaited()
    uow.commit.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_membership_cannot_deactivate_document(
    uow: AsyncMock,
    context: dict,
) -> None:
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = DeactivateDocument(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(
            document_id=context["document"].id,
            organization_id=context["organization_id"],
            requester_id=context["requester_id"],
        )

    uow.documents.update.assert_not_awaited()
