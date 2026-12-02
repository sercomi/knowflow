from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from knowflow.application.use_cases.documents.list_document_versions import (
    ListDocumentVersions,
)
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.domain.entities.membership import Membership
from knowflow.domain.entities.organization import Organization
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError


@pytest.fixture
def uow():
    unit_of_work = AsyncMock()
    unit_of_work.__aenter__.return_value = unit_of_work
    unit_of_work.__aexit__.return_value = None
    return unit_of_work


@pytest.fixture
def context(uow):
    organization_id = uuid4()
    requester_id = uuid4()
    document_id = uuid4()

    organization = Organization(name="Test organization")
    organization.id = organization_id

    membership = Membership(
        user_id=requester_id,
        organization_id=organization_id,
        role=MembershipRole.MEMBER,
    )

    document = Document(
        organization_id=organization_id,
        name="Technical documentation",
        id=document_id,
    )

    uow.organizations.get_by_id.return_value = organization
    uow.memberships.get_by_user_and_organization.return_value = membership
    uow.documents.get_by_id.return_value = document

    return {
        "organization_id": organization_id,
        "requester_id": requester_id,
        "document_id": document_id,
    }


@pytest.mark.asyncio
async def test_returns_document_versions(uow, context):
    now = datetime.now(UTC)
    versions = [
        DocumentVersion(
            document_id=context["document_id"],
            organization_id=context["organization_id"],
            version_number=2,
            storage_key=str(uuid4()),
            original_filename="document-v2.pdf",
            content_type="application/pdf",
            size_bytes=200,
            checksum_sha256="b" * 64,
            created_by=context["requester_id"],
            created_at=now,
        ),
        DocumentVersion(
            document_id=context["document_id"],
            organization_id=context["organization_id"],
            version_number=1,
            storage_key=str(uuid4()),
            original_filename="document-v1.pdf",
            content_type="application/pdf",
            size_bytes=100,
            checksum_sha256="a" * 64,
            created_by=context["requester_id"],
            created_at=now,
        ),
    ]
    uow.document_versions.list_by_document.return_value = versions

    use_case = ListDocumentVersions(uow)

    result = await use_case.execute(**context)

    assert len(result) == 2
    assert result[0].version_number == 2
    assert result[1].version_number == 1
    assert result[0].original_filename == "document-v2.pdf"
    uow.document_versions.list_by_document.assert_awaited_once_with(
        context["document_id"], context["organization_id"]
    )


@pytest.mark.asyncio
async def test_rejects_inactive_organization(uow, context):
    uow.organizations.get_by_id.return_value.is_active = False

    use_case = ListDocumentVersions(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(**context)

    uow.memberships.get_by_user_and_organization.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_missing_membership(uow, context):
    uow.memberships.get_by_user_and_organization.return_value = None

    use_case = ListDocumentVersions(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(**context)

    uow.documents.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_inactive_membership(uow, context):
    uow.memberships.get_by_user_and_organization.return_value.is_active = False

    use_case = ListDocumentVersions(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(**context)

    uow.documents.get_by_id.assert_not_awaited()


@pytest.mark.asyncio
async def test_rejects_missing_document(uow, context):
    uow.documents.get_by_id.return_value = None

    use_case = ListDocumentVersions(uow)

    with pytest.raises(EntityNotFoundError):
        await use_case.execute(**context)

    uow.document_versions.list_by_document.assert_not_awaited()
