from uuid import UUID, uuid4

import httpx2
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.use_cases.organizations import AddMember, AddMemberCommand
from knowflow.domain.enums.membership_role import MembershipRole
from knowflow.infrastructure.database.models import UserModel
from knowflow.infrastructure.database.models.membership import MembershipModel
from knowflow.infrastructure.database.models.organization import OrganizationModel
from knowflow.infrastructure.database.unit_of_work import SqlAlchemyUnitOfWork
from tests.conftest import AuthenticatedOrganization


@pytest.mark.asyncio
async def test_create_organization_returns_created_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization
    headers = {"Authorization": f"Bearer {context.access_token}"}

    response = await client.post(
        "/api/v1/organizations",
        headers=headers,
        json={"name": "New organization"},
    )

    assert response.status_code == 201

    payload = response.json()

    organization_id = UUID(payload["id"])

    assert payload["name"] == "New organization"
    assert payload["is_active"] is True
    assert UUID(payload["id"])
    assert payload["created_at"]

    async with session_factory() as session:
        organization = await session.scalar(
            select(OrganizationModel).where(
                OrganizationModel.id == organization_id,
            )
        )
        membership = await session.scalar(
            select(MembershipModel).where(
                MembershipModel.organization_id == organization_id,
                MembershipModel.user_id == context.user_id,
            )
        )

    assert organization is not None
    assert organization.name == "New organization"

    assert membership is not None
    assert membership.role == MembershipRole.OWNER


@pytest.mark.asyncio
async def test_create_organization_requires_authentication(
    client: httpx2.AsyncClient,
) -> None:
    response = await client.post(
        "/api/v1/organizations",
        json={"name": "Unauthorized organization"},
    )

    assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role",
    [MembershipRole.MEMBER, MembershipRole.ADMIN],
)
async def test_owner_can_add_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
    role: MembershipRole,
) -> None:
    context = authenticated_organization

    email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    user_id = UUID(register_response.json()["id"])

    headers = {
        "Authorization": f"Bearer {context.access_token}",
    }

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers=headers,
        json={
            "user_id": str(user_id),
            "role": role.value,
        },
    )

    assert response.status_code == 201

    payload = response.json()

    assert UUID(payload["id"])
    assert payload["user_id"] == str(user_id)
    assert payload["organization_id"] == str(context.organization_id)
    assert payload["role"] == role.value
    assert payload["is_active"] is True

    async with session_factory() as session:
        membership = await session.scalar(
            select(MembershipModel).where(
                MembershipModel.user_id == user_id,
                MembershipModel.organization_id == context.organization_id,
            )
        )

    assert membership is not None
    assert membership.role == role


@pytest.mark.asyncio
async def test_add_member_requires_authentication(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/members",
        json={
            "user_id": str(uuid4()),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_add_member_rejects_owner_role(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    context = authenticated_organization

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
        json={
            "user_id": str(uuid4()),
            "role": MembershipRole.OWNER.value,
        },
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_owner_cannot_add_duplicate_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    context = authenticated_organization
    email = f"{uuid4().hex}@example.com"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "SecurePassword123!",
        },
    )
    assert register_response.status_code == 201
    user_id = UUID(register_response.json()["id"])

    headers = {"Authorization": f"Bearer {context.access_token}"}
    url = f"/api/v1/organizations/{context.organization_id}/members"
    payload = {
        "user_id": str(user_id),
        "role": MembershipRole.MEMBER.value,
    }

    first_response = await client.post(
        url,
        headers=headers,
        json=payload,
    )
    assert first_response.status_code == 201

    second_response = await client.post(
        url,
        headers=headers,
        json=payload,
    )
    assert second_response.status_code == 409


@pytest.mark.asyncio
async def test_member_cannot_add_other_members(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization

    # Register the member who will attempt to add another user.
    member_email = f"{uuid4().hex}@example.com"
    password = "SecurePassword123!"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": member_email, "password": password},
    )
    assert register_response.status_code == 201
    member_id = UUID(register_response.json()["id"])

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await AddMember(uow).execute(
            AddMemberCommand(
                organization_id=context.organization_id,
                requester_id=context.user_id,
                user_id=member_id,
                role=MembershipRole.MEMBER,
            )
        )

    # Authenticate as the new member.
    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": member_email, "password": password},
    )
    assert login_response.status_code == 200
    member_token = login_response.json()["access_token"]

    # Register another user to invite.
    invited_email = f"{uuid4().hex}@example.com"
    invited_response = await client.post(
        "/api/v1/auth/register",
        json={"email": invited_email, "password": password},
    )
    assert invited_response.status_code == 201
    invited_user_id = UUID(invited_response.json()["id"])

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {member_token}"},
        json={
            "user_id": str(invited_user_id),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_non_member_cannot_add_members(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    password = "SecurePassword123!"

    # Register a user who does not belong to the organization.
    outsider_email = f"{uuid4().hex}@example.com"
    outsider_response = await client.post(
        "/api/v1/auth/register",
        json={"email": outsider_email, "password": password},
    )
    assert outsider_response.status_code == 201

    outsider_login = await client.post(
        "/api/v1/auth/login",
        json={"email": outsider_email, "password": password},
    )
    assert outsider_login.status_code == 200
    outsider_token = outsider_login.json()["access_token"]

    # Register the user to be invited.
    invited_email = f"{uuid4().hex}@example.com"
    invited_response = await client.post(
        "/api/v1/auth/register",
        json={"email": invited_email, "password": password},
    )
    assert invited_response.status_code == 201
    invited_user_id = UUID(invited_response.json()["id"])

    response = await client.post(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/members",
        headers={"Authorization": f"Bearer {outsider_token}"},
        json={
            "user_id": str(invited_user_id),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_cannot_add_nonexistent_user(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    context = authenticated_organization

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "user_id": str(uuid4()),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_cannot_add_member_to_inactive_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization

    async with session_factory() as session:
        organization = await session.get(
            OrganizationModel,
            context.organization_id,
        )
        assert organization is not None
        organization.is_active = False
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "user_id": str(uuid4()),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_inactive_requester_membership_cannot_add_member(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization

    async with session_factory() as session:
        membership = await session.scalar(
            select(MembershipModel).where(
                MembershipModel.user_id == context.user_id,
                MembershipModel.organization_id == context.organization_id,
            )
        )
        assert membership is not None
        membership.is_active = False
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "user_id": str(uuid4()),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_cannot_add_inactive_user(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization
    email = f"{uuid4().hex}@example.com"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "SecurePassword123!",
        },
    )
    assert register_response.status_code == 201
    user_id = UUID(register_response.json()["id"])

    async with session_factory() as session:
        user = await session.get(UserModel, user_id)
        assert user is not None
        user.is_active = False
        await session.commit()

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={
            "user_id": str(user_id),
            "role": MembershipRole.MEMBER.value,
        },
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_member_can_list_organization_members(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization
    password = "SecurePassword123!"
    email = f"{uuid4().hex}@example.com"

    # Register a new user.
    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201
    member_id = UUID(register_response.json()["id"])

    # Add the user to the organization as MEMBER.
    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await AddMember(uow).execute(
            AddMemberCommand(
                organization_id=context.organization_id,
                requester_id=context.user_id,
                user_id=member_id,
                role=MembershipRole.MEMBER,
            )
        )

    # Authenticate as the new member.
    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200
    member_token = login_response.json()["access_token"]

    # List organization members as MEMBER.
    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {member_token}"},
    )

    assert response.status_code == 200

    payload = response.json()
    assert isinstance(payload, list)

    returned_user_ids = {item["user_id"] for item in payload}

    assert str(context.user_id) in returned_user_ids
    assert str(member_id) in returned_user_ids

    member_membership = next(
        item for item in payload if item["user_id"] == str(member_id)
    )
    assert member_membership["role"] == MembershipRole.MEMBER.value


@pytest.mark.asyncio
async def test_list_organization_members_excludes_inactive_memberships(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization

    email = f"{uuid4().hex}@example.com"
    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "SecurePassword123!",
        },
    )
    assert register_response.status_code == 201
    user_id = UUID(register_response.json()["id"])

    async with SqlAlchemyUnitOfWork(session_factory) as uow:
        await AddMember(uow).execute(
            AddMemberCommand(
                organization_id=context.organization_id,
                requester_id=context.user_id,
                user_id=user_id,
                role=MembershipRole.MEMBER,
            )
        )

    async with session_factory() as session:
        membership = await session.scalar(
            select(MembershipModel).where(
                MembershipModel.user_id == user_id,
                MembershipModel.organization_id == context.organization_id,
            )
        )
        assert membership is not None
        membership.is_active = False
        await session.commit()

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 200

    returned_user_ids = {item["user_id"] for item in response.json()}
    assert str(user_id) not in returned_user_ids


@pytest.mark.asyncio
async def test_non_member_cannot_list_organization_members(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    password = "SecurePassword123!"
    email = f"{uuid4().hex}@example.com"

    register_response = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert register_response.status_code == 201

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    outsider_token = login_response.json()["access_token"]

    response = await client.get(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/members",
        headers={"Authorization": f"Bearer {outsider_token}"},
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_list_organization_members_requires_authentication(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.get(
        f"/api/v1/organizations/{authenticated_organization.organization_id}/members",
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_cannot_list_members_of_nonexistent_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    response = await client.get(
        f"/api/v1/organizations/{uuid4()}/members",
        headers={
            "Authorization": f"Bearer {authenticated_organization.access_token}",
        },
    )

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_cannot_list_members_of_inactive_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    context = authenticated_organization

    async with session_factory() as session:
        organization = await session.get(
            OrganizationModel,
            context.organization_id,
        )
        assert organization is not None
        organization.is_active = False
        await session.commit()

    response = await client.get(
        f"/api/v1/organizations/{context.organization_id}/members",
        headers={"Authorization": f"Bearer {context.access_token}"},
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_member_cannot_list_members_of_another_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
) -> None:
    password = "SecurePassword123!"

    # Register a second user.
    second_user_email = f"{uuid4().hex}@example.com"
    register_response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": second_user_email,
            "password": password,
        },
    )
    assert register_response.status_code == 201

    # Authenticate as the second user.
    login_response = await client.post(
        "/api/v1/auth/login",
        json={
            "email": second_user_email,
            "password": password,
        },
    )
    assert login_response.status_code == 200
    second_user_token = login_response.json()["access_token"]

    # Create a second organization.
    create_response = await client.post(
        "/api/v1/organizations",
        headers={"Authorization": f"Bearer {second_user_token}"},
        json={"name": "Second organization"},
    )
    assert create_response.status_code == 201

    second_organization_id = create_response.json()["id"]

    # Try to list members of the second organization using the first
    # organization's OWNER credentials.
    response = await client.get(
        f"/api/v1/organizations/{second_organization_id}/members",
        headers={
            "Authorization": (f"Bearer {authenticated_organization.access_token}"),
        },
    )

    assert response.status_code == 403
