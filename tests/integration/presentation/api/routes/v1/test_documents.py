from uuid import UUID, uuid4

import httpx2
import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.conftest import AuthenticatedOrganization

from knowflow.config import settings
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
