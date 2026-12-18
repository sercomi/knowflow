from unittest.mock import AsyncMock
from uuid import uuid4

import httpx2
import pytest
from fastapi import FastAPI
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from knowflow.application.dto.citation import Citation
from knowflow.application.dto.rag_response import RAGResponse
from knowflow.application.exceptions.llm_provider_error import LLMProviderError
from knowflow.application.exceptions.llm_provider_unavailable_error import (
    LLMProviderUnavailableError,
)
from knowflow.infrastructure.database.models.organization import OrganizationModel
from knowflow.presentation.api.dependencies.rag import (
    get_rag_query_service,
)
from tests.conftest import AuthenticatedOrganization


@pytest.mark.asyncio
async def test_rag_query_returns_answer_with_citations(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    citation = Citation(
        evidence_id="ev_test",
        document_id=uuid4(),
        document_version_id=uuid4(),
        chunk_id=uuid4(),
        chunk_index=0,
        content="Expected citation content",
        page_numbers=(1,),
        start_char=0,
        end_char=25,
    )

    rag_service = AsyncMock()
    rag_service.execute.return_value = RAGResponse(
        answer="KnowFlow utiliza PostgreSQL.",
        citations=(citation,),
        input_tokens=100,
        output_tokens=20,
        latency_ms=500,
        abstained=False,
    )

    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
        json={"query": "¿Qué base de datos utiliza KnowFlow?"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "KnowFlow utiliza PostgreSQL.",
        "citations": [
            {
                "evidence_id": "ev_test",
                "document_id": str(citation.document_id),
                "document_version_id": str(citation.document_version_id),
                "chunk_id": str(citation.chunk_id),
                "chunk_index": 0,
                "content": "Expected citation content",
                "page_numbers": [1],
                "start_char": 0,
                "end_char": 25,
            },
        ],
        "input_tokens": 100,
        "output_tokens": 20,
        "latency_ms": 500,
        "abstained": False,
    }

    rag_service.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_rag_query_returns_abstention_without_evidence(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization

    rag_service = AsyncMock()
    rag_service.execute.return_value = RAGResponse(
        answer="No dispongo de evidencia suficiente para responder.",
        citations=(),
        input_tokens=50,
        output_tokens=15,
        latency_ms=300,
        abstained=True,
    )

    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
        json={"query": "Pregunta sin evidencia disponible"},
    )

    assert response.status_code == 200
    assert response.json()["abstained"] is True
    assert response.json()["citations"] == []
    assert response.json()["answer"] == (
        "No dispongo de evidencia suficiente para responder."
    )

    rag_service.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_rag_query_rejects_non_member(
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

    login_response = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login_response.status_code == 200

    rag_service = AsyncMock()
    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={
            "Authorization": f"Bearer {login_response.json()['access_token']}",
        },
        json={"query": "Pregunta sobre documentación privada"},
    )

    assert response.status_code == 404
    rag_service.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_query_rejects_inactive_organization(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    session_factory: async_sessionmaker[AsyncSession],
    app: FastAPI,
) -> None:
    context = authenticated_organization

    async with session_factory() as session:
        await session.execute(
            update(OrganizationModel)
            .where(OrganizationModel.id == context.organization_id)
            .values(is_active=False)
        )
        await session.commit()

    rag_service = AsyncMock()
    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={"query": "Pregunta sobre documentación"},
    )

    assert response.status_code == 404
    rag_service.execute.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    ["", "   ", "\n\t"],
)
async def test_rag_query_rejects_empty_query(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
    query: str,
) -> None:
    context = authenticated_organization

    rag_service = AsyncMock()
    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
        json={"query": query},
    )

    assert response.status_code == 422
    rag_service.execute.assert_not_awaited()


@pytest.mark.asyncio
async def test_rag_query_returns_503_when_openai_is_not_configured(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    app.state.openai_client = None

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={
            "Authorization": f"Bearer {context.access_token}",
        },
        json={"query": "What does the documentation say?"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "RAG service is not configured",
    }


@pytest.mark.asyncio
async def test_rag_query_returns_503_when_provider_is_unavailable(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    rag_service = AsyncMock()
    rag_service.execute.side_effect = LLMProviderUnavailableError(
        "Provider unavailable"
    )
    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={"query": "What does the documentation say?"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "RAG provider is temporarily unavailable",
    }


@pytest.mark.asyncio
async def test_rag_query_returns_502_when_provider_returns_invalid_response(
    client: httpx2.AsyncClient,
    authenticated_organization: AuthenticatedOrganization,
    app: FastAPI,
) -> None:
    context = authenticated_organization
    rag_service = AsyncMock()
    rag_service.execute.side_effect = LLMProviderError("Invalid response")
    app.dependency_overrides[get_rag_query_service] = lambda: rag_service

    response = await client.post(
        f"/api/v1/organizations/{context.organization_id}/query",
        headers={"Authorization": f"Bearer {context.access_token}"},
        json={"query": "What does the documentation say?"},
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "RAG provider returned an invalid response",
    }
