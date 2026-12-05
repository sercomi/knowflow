from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.dto.process_document_version_result import (
    ProcessDocumentVersionResult,
)
from knowflow.application.use_cases.documents.deactivate_document import (
    DeactivateDocument,
)
from knowflow.config import settings
from knowflow.domain.entities.document import Document
from knowflow.domain.entities.document_version import DocumentVersion
from knowflow.domain.entities.membership import Membership
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.domain.exceptions import EntityNotFoundError
from knowflow.infrastructure.database.models.document import DocumentModel
from knowflow.infrastructure.database.models.document_version import (
    DocumentVersionModel,
)
from knowflow.infrastructure.database.models.membership import (
    MembershipModel,
)
from knowflow.infrastructure.database.models.organization import (
    OrganizationModel,
)
from knowflow.infrastructure.database.models.user import UserModel
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from knowflow.presentation.api.dependencies.documents import (
    get_process_document_version,
)
from tests.conftest import AuthenticatedOrganization
from tests.integration.helpers import create_organization


@pytest.mark.asyncio
async def test_upload_document_returns_created_document(
    client: httpx2.AsyncClient,
    authenticated_organization,
) -> None:
    organization_id = authenticated_organization.organization_id

    response = await client.post(
        f"/api/v1/organizations/{organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": (
                "example.txt",
                b"KnowFlow integration test",
                "text/plain",
            ),
        },
        data={"description": "Test document"},
    )

    assert response.status_code == 201

    payload = response.json()

    assert payload["created"] is True
    assert payload["document"]["organization_id"] == str(organization_id)
    assert payload["document"]["name"] == "example.txt"
    assert payload["document"]["description"] == "Test document"

    assert payload["version"]["version_number"] == 1
    assert payload["version"]["original_filename"] == "example.txt"
    assert payload["version"]["content_type"] == "text/plain"
    assert payload["version"]["size_bytes"] == len(b"KnowFlow integration test")
    assert len(payload["version"]["checksum_sha256"]) == 64
    assert UUID(payload["version"]["id"])


@pytest.mark.asyncio
async def test_upload_duplicate_document_returns_existing_version(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    organization_id = authenticated_organization.organization_id
    headers = {
        "Authorization": f"Bearer {authenticated_organization.access_token}",
    }
    file_content = b"KnowFlow duplicate integration test"

    first_response = await client.post(
        f"/api/v1/organizations/{organization_id}/documents",
        headers=headers,
        files={
            "file": ("example.txt", file_content, "text/plain"),
        },
    )

    second_response = await client.post(
        f"/api/v1/organizations/{organization_id}/documents",
        headers=headers,
        files={
            "file": ("another-name.txt", file_content, "text/plain"),
        },
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 200

    first_payload = first_response.json()
    second_payload = second_response.json()

    assert first_payload["created"] is True
    assert second_payload["created"] is False

    assert second_payload["document"]["id"] == first_payload["document"]["id"]
    assert second_payload["version"]["id"] == first_payload["version"]["id"]
    assert second_payload["version"]["version_number"] == 1


@pytest.mark.asyncio
async def test_upload_document_rejects_unsupported_extension(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.exe", b"invalid content", "application/octet-stream"),
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_upload_document_rejects_invalid_pdf(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.pdf", b"Not a PDF document", "application/pdf"),
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_upload_document_rejects_invalid_utf8_txt(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.txt", b"\xff\xfe\xfa", "text/plain"),
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_upload_document_requires_authentication(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        files={
            "file": ("example.txt", b"Some content", "text/plain"),
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_upload_document_rejects_invalid_token(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={"Authorization": "Bearer invalid-token"},
        files={
            "file": ("example.txt", b"Some content", "text/plain"),
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_upload_document_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    other_email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": other_email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": other_email, "password": password},
    )
    assert login_response.status_code == 200

    other_token = login_response.json()["access_token"]

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={"Authorization": f"Bearer {other_token}"},
        files={
            "file": ("example.txt", b"Unauthorized content", "text/plain"),
        },
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_upload_duplicate_does_not_create_new_version(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    organization_id = authenticated_organization.organization_id
    headers = {
        "Authorization": f"Bearer {authenticated_organization.access_token}",
    }
    content = b"Unique document content for persistence test"

    for _ in range(2):
        response = await client.post(
            f"/api/v1/organizations/{organization_id}/documents",
            headers=headers,
            files={
                "file": ("example.txt", content, "text/plain"),
            },
        )

        assert response.status_code in (200, 201)

    async with session_factory() as session:
        documents = await session.scalars(
            select(DocumentModel).where(
                DocumentModel.organization_id == organization_id,
            )
        )
        versions = await session.scalars(
            select(DocumentVersionModel).where(
                DocumentVersionModel.organization_id == organization_id,
            )
        )

        assert len(list(documents)) == 1
        assert len(list(versions)) == 1


@pytest.mark.asyncio
async def test_upload_document_rejects_inactive_user(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        await session.execute(
            update(UserModel)
            .where(
                UserModel.id == authenticated_organization.user_id,
            )
            .values(is_active=False)
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.txt", b"Inactive user content", "text/plain"),
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_upload_document_rejects_inactive_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        await session.execute(
            update(OrganizationModel)
            .where(
                OrganizationModel.id == authenticated_organization.organization_id,
            )
            .values(is_active=False)
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.txt", b"Inactive organization content", "text/plain"),
        },
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_upload_document_rejects_inactive_membership(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        membership = await session.scalar(
            select(MembershipModel).where(
                MembershipModel.user_id == authenticated_organization.user_id,
                MembershipModel.organization_id
                == authenticated_organization.organization_id,
            )
        )

        assert membership is not None

        await session.execute(
            update(MembershipModel)
            .where(MembershipModel.id == membership.id)
            .values(is_active=False)
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
        files={
            "file": ("example.txt", b"Inactive membership content", "text/plain"),
        },
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_upload_document_rejects_file_exceeding_max_size(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    content = b"a" * (settings.max_document_size_bytes + 1)

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
        headers={"Authorization": f"Bearer {authenticated_organization.access_token}"},
        files={"file": ("large.txt", content, "text/plain")},
    )

    print(response.json())
    assert response.status_code == 413
    assert response.json()["detail"] == "File exceeds maximum allowed size"


@pytest.mark.asyncio
async def test_list_documents_returns_documents(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        url,
        headers=headers,
        files={
            "file": (
                "architecture.txt",
                b"Architecture documentation",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    response = await client.get(
        url,
        headers=headers,
    )

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["name"] == "architecture.txt"


@pytest.mark.asyncio
async def test_list_documents_applies_pagination(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    url = f"/api/v1/organizations/{context.organization_id}/documents"

    for filename, content in [
        ("first.txt", b"First document"),
        ("second.txt", b"Second document"),
        ("third.txt", b"Third document"),
    ]:
        response = await client.post(
            url,
            headers=headers,
            files={"file": (filename, content, "text/plain")},
        )
        assert response.status_code == 201

    response = await client.get(
        url,
        headers=headers,
        params={"offset": 1, "limit": 1},
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offset", "limit"),
    [
        (-1, 10),
        (0, 0),
        (0, 101),
    ],
)
async def test_list_documents_rejects_invalid_pagination(
    client,
    authenticated_organization,
    offset: int,
    limit: int,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents",
        headers=headers,
        params={"offset": offset, "limit": limit},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_list_documents_requires_authentication(
    client,
    authenticated_organization,
):
    response = await client.get(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/documents",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_list_documents_does_not_return_other_organization_documents(
    client,
    authenticated_organization,
    session_factory,
):

    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    other_organization_id = await create_organization(
        session_factory=session_factory,
        user_id=context.user_id,
        name="Other organization",
    )

    other_document = DocumentModel(
        organization_id=other_organization_id,
        name="Other organization document",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(
            Document(
                organization_id=other_organization_id,
                name="Other organization document",
            )
        )
        await uow.commit()

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents",
        headers=headers,
    )

    assert response.status_code == 200
    assert all(
        item["organization_id"] == str(context.organization_id)
        for item in response.json()
    )
    assert all(item["name"] != other_document.name for item in response.json())


@pytest.mark.asyncio
async def test_list_documents_excludes_deactivated_documents(
    client,
    authenticated_organization,
    session_factory,
):
    from knowflow.application.use_cases.documents.deactivate_document import (
        DeactivateDocument,
    )
    from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork

    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        url,
        headers=headers,
        files={
            "file": (
                "to-deactivate.txt",
                b"Document to deactivate",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = upload_response.json()["document"]["id"]

    use_case = DeactivateDocument(
        SqlAlchemyUnitOfWork(session_factory),
    )
    await use_case.execute(
        document_id=UUID(document_id),
        organization_id=context.organization_id,
        requester_id=context.user_id,
    )

    response = await client.get(url, headers=headers)

    assert response.status_code == 200
    assert all(document["id"] != document_id for document in response.json())


@pytest.mark.asyncio
async def test_get_document_returns_document(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "architecture.txt",
                b"Architecture documentation",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = upload_response.json()["document"]["id"]

    response = await client.get(
        f"{base_url}/{document_id}",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json()["id"] == document_id
    assert response.json()["name"] == "architecture.txt"
    assert response.json()["organization_id"] == str(context.organization_id)


@pytest.mark.asyncio
async def test_get_document_returns_404_when_document_does_not_exist(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents/{uuid4()}",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_document_requires_authentication(
    client,
    authenticated_organization,
):
    context = authenticated_organization

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents/{uuid4()}",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_get_document_does_not_return_other_organization_document(
    client,
    authenticated_organization,
    session_factory,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    other_organization_id = await create_organization(
        session_factory=session_factory,
        user_id=context.user_id,
        name="Other organization",
    )

    other_document = Document(
        organization_id=other_organization_id,
        name="Private document",
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(other_document)
        await uow.commit()

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents/{other_document.id}",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_get_document_returns_404_when_document_is_deactivated(
    client,
    authenticated_organization,
    session_factory,
):

    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "inactive.txt",
                b"Inactive document",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = UUID(upload_response.json()["document"]["id"])

    use_case = DeactivateDocument(
        SqlAlchemyUnitOfWork(session_factory),
    )
    await use_case.execute(
        document_id=document_id,
        organization_id=context.organization_id,
        requester_id=context.user_id,
    )

    response = await client.get(
        f"{base_url}/{document_id}",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_list_document_versions_returns_versions(
    client,
    authenticated_organization,
    session_factory,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "architecture-v1.txt",
                b"Architecture version one",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = UUID(upload_response.json()["document"]["id"])
    now = datetime.now(UTC)

    second_version = DocumentVersion(
        document_id=document_id,
        organization_id=context.organization_id,
        version_number=2,
        storage_key=str(uuid4()),
        original_filename="architecture-v2.txt",
        content_type="text/plain",
        size_bytes=25,
        checksum_sha256=uuid4().hex + uuid4().hex,
        created_by=context.user_id,
        created_at=now,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.document_versions.create(second_version)
        await uow.commit()

    response = await client.get(
        f"{base_url}/{document_id}/versions",
        headers=headers,
    )

    assert response.status_code == 200

    versions = response.json()

    assert len(versions) == 2
    assert [version["version_number"] for version in versions] == [2, 1]
    assert versions[0]["original_filename"] == "architecture-v2.txt"
    assert versions[1]["original_filename"] == "architecture-v1.txt"


@pytest.mark.asyncio
async def test_list_document_versions_does_not_return_other_organization_versions(
    client,
    authenticated_organization,
    session_factory,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    other_organization_id = await create_organization(
        session_factory=session_factory,
        user_id=context.user_id,
        name="Other organization",
    )

    other_document = Document(
        organization_id=other_organization_id,
        name="Private document",
    )

    now = datetime.now(UTC)
    other_version = DocumentVersion(
        document_id=other_document.id,
        organization_id=other_organization_id,
        version_number=1,
        storage_key=str(uuid4()),
        original_filename="private.txt",
        content_type="text/plain",
        size_bytes=20,
        checksum_sha256=uuid4().hex + uuid4().hex,
        created_by=context.user_id,
        created_at=now,
    )

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.documents.create(other_document)
        await uow.document_versions.create(other_version)
        await uow.commit()

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents/{other_document.id}/versions",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_list_document_versions_returns_404_for_deactivated_document(
    client,
    authenticated_organization,
    session_factory,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "inactive.txt",
                b"Document to deactivate",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = UUID(upload_response.json()["document"]["id"])

    use_case = DeactivateDocument(
        SqlAlchemyUnitOfWork(session_factory),
    )
    await use_case.execute(
        document_id=document_id,
        organization_id=context.organization_id,
        requester_id=context.user_id,
    )

    response = await client.get(
        f"{base_url}/{document_id}/versions",
        headers=headers,
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_list_document_versions_requires_authentication(
    client,
    authenticated_organization,
):
    context = authenticated_organization

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/documents/{uuid4()}/versions",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_deactivate_document_returns_204(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "to-deactivate.txt",
                b"Document to deactivate",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = upload_response.json()["document"]["id"]

    response = await client.delete(
        f"{base_url}/{document_id}",
        headers=headers,
    )

    assert response.status_code == 204
    assert response.content == b""


@pytest.mark.asyncio
async def test_deactivated_document_is_hidden_from_api(
    client,
    authenticated_organization,
):
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "hidden.txt",
                b"Document to hide",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = upload_response.json()["document"]["id"]

    delete_response = await client.delete(
        f"{base_url}/{document_id}",
        headers=headers,
    )
    assert delete_response.status_code == 204

    detail_response = await client.get(
        f"{base_url}/{document_id}",
        headers=headers,
    )
    assert detail_response.status_code == 404

    list_response = await client.get(
        base_url,
        headers=headers,
    )
    assert list_response.status_code == 200
    assert all(document["id"] != document_id for document in list_response.json())


@pytest.mark.asyncio
async def test_member_cannot_deactivate_document(
    client,
    authenticated_organization,
    session_factory,
):
    context = authenticated_organization
    owner_headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=owner_headers,
        files={
            "file": (
                "restricted.txt",
                b"Restricted document",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201
    document_id = upload_response.json()["document"]["id"]

    member_email = f"{uuid4().hex}@example.com"
    member_password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": member_email,
            "password": member_password,
        },
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": member_email,
            "password": member_password,
        },
    )
    assert login_response.status_code == 200

    member_id = UUID(register_response.json()["id"])

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await uow.memberships.create(
            Membership(
                user_id=member_id,
                organization_id=context.organization_id,
                role=MembershipRole.MEMBER,
            )
        )
        await uow.commit()

    member_headers = {
        "Authorization": f"Bearer {login_response.json()['access_token']}"
    }

    response = await client.delete(
        f"{base_url}/{document_id}",
        headers=member_headers,
    )

    assert response.status_code == 404

    detail_response = await client.get(
        f"{base_url}/{document_id}",
        headers=owner_headers,
    )
    assert detail_response.status_code == 200


@pytest.mark.asyncio
async def test_process_document_version_returns_created_chunks(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "architecture.txt",
                b"KnowFlow architecture documentation",
                "text/plain",
            )
        },
    )

    assert upload_response.status_code == 201

    payload = upload_response.json()
    document_id = UUID(payload["document"]["id"])
    version_id = UUID(payload["version"]["id"])

    process_use_case = AsyncMock()
    process_use_case.execute.return_value = ProcessDocumentVersionResult(
        document_id=document_id,
        document_version_id=version_id,
        chunks_created=3,
    )

    app.dependency_overrides[get_process_document_version] = lambda: process_use_case

    response = await client.post(
        f"{base_url}/{document_id}/versions/{version_id}/process",
        headers=headers,
    )

    assert response.status_code == 200
    assert response.json() == {
        "document_id": str(document_id),
        "document_version_id": str(version_id),
        "chunks_created": 3,
    }

    process_use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_document_version_requires_authentication(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    context = authenticated_organization

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}"
        f"/documents/{uuid4()}/versions/{uuid4()}/process",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_process_document_version_rejects_non_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    app.dependency_overrides[get_process_document_version] = lambda: AsyncMock()

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}"
        f"/documents/{uuid4()}/versions/{uuid4()}/process",
        headers={"Authorization": (f"Bearer {login_response.json()['access_token']}")},
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_process_document_version_rejects_nonexistent_document(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    process_use_case = AsyncMock()

    app.dependency_overrides[get_process_document_version] = lambda: process_use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}"
        f"/documents/{uuid4()}/versions/{uuid4()}/process",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
    )

    assert response.status_code == 404
    process_use_case.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_document_version_rejects_nonexistent_version(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    upload_response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/documents",
        headers=headers,
        files={
            "file": (
                "architecture.txt",
                b"KnowFlow architecture documentation",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    document_id = UUID(upload_response.json()["document"]["id"])
    process_use_case = AsyncMock()

    process_use_case = AsyncMock()
    process_use_case.execute.side_effect = EntityNotFoundError(
        "Document version not found"
    )

    app.dependency_overrides[get_process_document_version] = lambda: process_use_case

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}"
        f"/documents/{document_id}/versions/{uuid4()}/process",
        headers=headers,
    )

    assert response.status_code == 404
    process_use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_document_version_rejects_version_from_another_document(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    first_upload = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "first.txt",
                b"First document content",
                "text/plain",
            )
        },
    )
    assert first_upload.status_code == 201

    second_upload = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "second.txt",
                b"Second document content",
                "text/plain",
            )
        },
    )
    assert second_upload.status_code == 201

    first_document_id = UUID(first_upload.json()["document"]["id"])
    second_version_id = UUID(second_upload.json()["version"]["id"])

    process_use_case = AsyncMock()
    process_use_case.execute.side_effect = EntityNotFoundError(
        "Document version not found"
    )

    app.dependency_overrides[get_process_document_version] = lambda: process_use_case

    response = await client.post(
        f"{base_url}/{first_document_id}/versions/{second_version_id}/process",
        headers=headers,
    )

    assert response.status_code == 404
    process_use_case.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_document_version_rejects_inactive_document(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}
    base_url = f"/api/v1/organizations/{context.organization_id}/documents"

    upload_response = await client.post(
        base_url,
        headers=headers,
        files={
            "file": (
                "architecture.txt",
                b"KnowFlow architecture documentation",
                "text/plain",
            )
        },
    )
    assert upload_response.status_code == 201

    payload = upload_response.json()
    document_id = UUID(payload["document"]["id"])
    version_id = UUID(payload["version"]["id"])

    deactivate_response = await client.delete(
        f"{base_url}/{document_id}",
        headers=headers,
    )
    assert deactivate_response.status_code == 204

    process_use_case = AsyncMock()
    app.dependency_overrides[get_process_document_version] = lambda: process_use_case

    response = await client.post(
        f"{base_url}/{document_id}/versions/{version_id}/process",
        headers=headers,
    )

    assert response.status_code == 404
    process_use_case.execute.assert_not_awaited()
